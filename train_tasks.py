"""Standing, walking, or one policy for both, for the printed robot (twin).

python3 train_tasks.py stand|walk|both [--steps 60] [--threads 12] [--out NAME] [--init FILE.pt] [--set tau=.1 height=20 ...]

Writes runs/NAME.pt and prints progress. Never touches twin_policy.pt.

What differs from train.py:
  * a robot is either WALKING (step clock runs) or STANDING (clock inputs are both 0, feet should stay down, steps only to recover)
  * a small estimator learns body speed, height and foot contact from the sensor history, and feeds the controller
  * a longer sensor history, a longer possible delay, and rewards that make crouching and motor torque expensive
  * the servo behaves like a measured 12 V STS3215 (see SERVO) instead of the assumed values in mini_tron.xml; --set servo=0 goes back
  * motor heating (torque squared, averaged over 1 s, hottest joint) is limited directly, because that is what the servo's continuous rating means
  * left/right symmetry comes from mirrored copies of the training data; penalties and pushes grow only while the robots stay up
"""
import sys, os, re, time, json, argparse
if 'twin' not in sys.argv: sys.argv.append('twin')       # robots.py picks the 12 V servo limits from the command line
import numpy as np, mujoco, torch, torch.nn as nn
import robots
from train import Env, OBS1, DT, SUB, PERIOD, SCALE, MIR_I, MIR_S

HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(HERE, 'runs')
HIST, NPRIV, NEST = 10, 14, 6                             # frames of history, extra critic inputs, estimator outputs

# 12 V STS3215 as identified by Rhoban BAM (github.com/Rhoban/bam, params/feetech_sts3215_12V, fits m1 to m6): friction 0.15-0.20 N.m,
# rotor inertia 0.023-0.028 kg.m2, back-EMF kt^2/R = 1.22 N.m.s/rad, target speed limit 4.93 rad/s, 18 N.m/rad at firmware P = 16.
# The back-EMF sits inside the motor, so the torque sensor reads what the motor really delivers. Not yet checked on this robot's servos.
SERVO = dict(kp=18.2, emf=1.22, damping=.04, armature=(.018, .026, .035), friction=(.10, .17, .30), speed=4.93)

CFG = dict(
    # commands and disturbances
    p_stand=.25, p_place=.12, vx_lo=-.15, vx_hi=.35, vy=.12, wz=.6, push=.6, delay=5, servo=1, tilt=.025, period=PERIOD, period_var=.12, ramp=.35, aug=1, sym=0,
    # rewards shared by both modes (per 50 Hz step, before the common factor .05)
    alive=1., up=1., height=16., drop=0., vz=1., wxy=.03, tau=.02, heat=.5, heat_at=.64, jv=.0008, da=.03, dda=.012, slip=.2, limit=2., land=0.,
    # walking
    vel=2., vel_s=.03, yaw=1., yaw_s=.06, yaw_w=1., contact=.6, swing=1.2, swing_h=.020, swing_s=.0001, roll=.3,
    # standing
    still=1.5, still_s=.04, feet=.5, pose=.75, sjv=.002)


_xml = re.sub(r'<(geom class="visual"|mesh )[^>]*/>', '', open(robots.TWIN).read())
def light_model(name):
    """the robot without its display meshes: 0.3 MB instead of 88 MB per copy, exactly the same physics"""
    return mujoco.MjModel.from_xml_string(_xml)
robots.model = light_model


class TaskEnv(Env):
    def __init__(self, task, n, threads=12, seed=0, randomize=True, variants=128, cfg=None):
        self.task, self.c = task, {**CFG, **(cfg or {})}; self.stand = np.zeros(n, bool); self.h2 = np.zeros((n, 6)); self.k = self.kp = 1.; self.lc = np.ones((n, 2), bool); self.pend = np.zeros(n, bool); self.gb = np.zeros((n, 2)); self.goal = None
        self.per = np.full(n, self.c['period'])
        super().__init__('twin', n, threads, seed, randomize, variants)
        self.hist = np.repeat(self.hist[:, -1:], HIST, 1); self.goal = self.tgt.copy(); self.clip = 0.
        if randomize: self.push = self.c['push']; self.delay[:] = self.rng.integers(0, int(self.c['delay']) + 1, n)

    def variant(self, rnd):
        m = super().variant(rnd)
        if self.c['servo']:
            u, S = self.rng.uniform, SERVO; k = S['kp'] * (u(.87, 1.13, 6) if rnd else np.ones(6)); e = S['emf'] * (u(.9, 1.1) if rnd else 1)
            m.actuator_gainprm[:, 0] = k; m.actuator_biasprm[:, 1] = -k; m.actuator_biasprm[:, 2] = -e; m.dof_damping[6:] = S['damping']
            m.dof_armature[6:] = u(S['armature'][0], S['armature'][2]) if rnd else S['armature'][1]
            m.dof_frictionloss[6:] = u(S['friction'][0], S['friction'][2], 6) if rnd else S['friction'][1]
        return m

    def servo_targets(self, new):
        """what the motors follow in each physics step: the old target until the message arrives, and never faster than the servo's own limit"""
        k = np.arange(SUB)[None, :, None]; goal = np.where(k < self.delay[:, None, None], self.goal[:, None], new[:, None]); self.goal = new
        if not self.c['servo']: self.tgt = new; return goal
        d = SERVO['speed'] * .004; x = self.tgt; out = []
        for j in range(SUB): x = x + np.clip(goal[:, j] - x, -d, d); out.append(x)
        self.tgt = x; return np.stack(out, 1)

    def new_cmd(self, i):
        k, u, c = len(i), self.rng.uniform, self.c
        a = np.stack([u(c['vx_lo'], c['vx_hi'], k), u(-c['vy'], c['vy'], k), u(-c['wz'], c['wz'], k)], 1)
        z = self.rng.random(k); a[(z < .25), 1:] = 0; a[(z >= .25) & (z < .4), :2] = 0      # straight only, turn on the spot only
        was = self.stand[i]
        s = np.full(k, self.task == 'stand') if self.task != 'both' else self.rng.random(k) < c['p_stand']
        a[s | (self.rng.random(k) < c['p_place'])] = 0
        self.cmd[i] = a; self.stand[i] = s & (was | (self.t[i] == 0)); self.pend[i] = s & ~self.stand[i]      # a walking robot stops its clock once the swing foot is down
        if self.rand: self.per[i] = c['period'] + u(-c['period_var'], c['period_var'], k)
        g = was & ~s; self.phase[i[g]] = np.where(self.rng.random(g.sum()) < .5, 0, .5)      # start walking with either foot

    def reset(self, mask):
        super().reset(mask); i = np.flatnonzero(mask); self.h2[i] = 0; self.lc[i] = True
        if self.goal is not None: self.goal[i] = self.q0
        if self.rand and len(i): self.gb[i] = self.rng.normal(0, self.c['tilt'], (len(i), 2))
        if self.rand and len(i): self.delay[i] = self.rng.integers(0, int(self.c['delay']) + 1, len(i))

    def frame(self):
        f = super().frame(); f[:, 3:5] += self.gb; f[:, 27:29] *= ~self.stand[:, None]; return f

    def priv(self): return np.concatenate([super().priv(), self.h2.astype(np.float32)], 1)

    def target(self):
        """what the estimator should output: body speed x3, height error x10, left and right foot contact"""
        s = self.sens
        return np.concatenate([s[:, 3:6] * 2, (self.S[:, 3:4] - self.h0) * 10, (s[:, 18:20] > .3)], 1).astype(np.float32)

    def step(self, a):
        c = self.c; a = np.clip(a, -2.5, 2.5); raw = self.q0 + a * SCALE; new = np.clip(raw, self.lo, self.hi)
        st, se = self.pool.rollout(self.ml, self.datas, self.S, self.servo_targets(new))
        self.S = np.array(st[:, -1]); self.sens = np.array(se[:, -1]); touch = se[:, :, 18:20].mean(1); tau = np.array(se[:, :, 20:26])
        self.tau, self.touch = tau, touch; self.t += 1; old = self.phase
        self.phase = np.where(self.stand, self.phase, (self.phase + DT / self.per) % 1); half = (old >= .5) != (self.phase >= .5)
        self.stand |= self.pend & half; self.pend &= ~half
        fr = self.frame(); s = self.sens; q, v = self.S[:, 1:14], self.S[:, 14:26]; w = (~self.stand).astype(float); z = 1 - w
        vb = s[:, 3:6]; con = touch > .3; land = con & ~self.lc; self.lc = con; self.con = con; g2 = (self.g[:, :2] ** 2).sum(1); t2 = (tau ** 2).mean(1); self.h2 += (t2 - self.h2) * DT; p = self.k
        ph = np.stack([self.phase, (self.phase + .5) % 1], 1); sw = np.clip(np.sin(2 * np.pi * ph), 0, 1); want = ph >= .5
        fz = s[:, [8, 11]] - self.r; self.fz = fz; fv = np.linalg.norm(s[:, 12:18].reshape(-1, 2, 3)[:, :, :2], axis=2)
        ev = ((vb[:, :2] - self.cmd[:, :2]) ** 2).sum(1); ew = (v[:, 5] - self.cmd[:, 2]) ** 2; dq = q[:, 7:] - self.q0; jv2 = (v[:, 6:] ** 2).sum(1)
        R = dict(
            alive=c['alive'] + 0 * g2, up=c['up'] * np.exp(-g2 / .03), height=-c['height'] * np.abs(q[:, 2] - self.h0 + c['drop']),
            vz=-c['vz'] * vb[:, 2] ** 2, wxy=-c['wxy'] * (v[:, 3:5] ** 2).sum(1), slip=-c['slip'] * (con * fv).sum(1),
            tau=-c['tau'] * t2.sum(1), heat=-c['heat'] * np.clip(self.h2.max(1) / robots.RATED ** 2 - c['heat_at'], 0, 6),
            jv=-c['jv'] * jv2, da=-c['da'] * ((a - self.act) ** 2).sum(1), dda=-c['dda'] * ((a - 2 * self.act + self.act2) ** 2).sum(1),
            limit=-c['limit'] * np.abs(raw - new).sum(1), land=-c['land'] * land.sum(1),
            vel=w * c['vel'] * np.exp(-ev / c['vel_s']), yaw=w * (c['yaw'] * np.exp(-ew / c['yaw_s']) + c['yaw_w'] * np.exp(-ew / .25)), contact=w * c['contact'] * (con == want).mean(1),
            swing=w * c['swing'] * np.exp(-(fz - c['swing_h'] * sw) ** 2 / c['swing_s']).mean(1), roll=-w * c['roll'] * (q[:, [7, 10]] ** 2).sum(1),
            still=z * c['still'] * np.exp(-(ev + .1 * ew) / c['still_s']), feet=z * c['feet'] * (con.all(1) | (g2 > .02) | (ev > .0225)), pose=-z * c['pose'] * (dq ** 2).sum(1), sjv=-z * c['sjv'] * jv2)
        for t in ('height', 'tau', 'heat', 'jv', 'sjv', 'da', 'dda', 'slip', 'pose', 'wxy', 'land'): R[t] = R[t] * p
        self.R = R; rew = sum(R.values()); self.clip = (rew < 0).mean(); self.act2 = self.act; self.act = a.copy()
        dead = (q[:, 2] < .72 * self.h0) | (self.g[:, 2] > -.72) | ~np.isfinite(self.S).all(1)
        rew = np.where(dead, -2., np.maximum(rew, 0.)) * .05; to = self.t >= 1000
        fr[:, 21:27] = self.act; self.hist = np.concatenate([self.hist[:, 1:], fr[:, None]], 1)
        if self.rand:
            i = np.flatnonzero(self.rng.random(self.n) < 1 / 250); self.new_cmd(i)
            i = np.flatnonzero(self.rng.random(self.n) < 1 / 200); self.S[i, 14:16] += self.kp * self.rng.uniform(-self.push, self.push, (len(i), 2))
        return rew.astype(np.float32), dead, to


def mlp(i, o, h=(256, 128, 64)):
    L = []
    for k in h: L += [nn.Linear(i, k), nn.ELU()]; i = k
    return nn.Sequential(*L, nn.Linear(i, o))


class Policy(nn.Module):
    """estimator + actor (what runs on the robot) and critic (training only)"""
    def __init__(self):
        super().__init__(); o = OBS1 * HIST
        self.est, self.pi, self.v = mlp(o, NEST, (256, 128)), mlp(o + NEST, 6), mlp(o + NPRIV, 1); self.ls = nn.Parameter(torch.full((6,), -1.05))
        with torch.no_grad(): self.pi[-1].weight.mul_(.1); self.pi[-1].bias.zero_()

    def mean(self, o): return self.pi(torch.cat([o, self.est(o).detach()], 1))


def train(task, steps, threads, out, init=None, cfg=None, N=2048, T=24, seed=0):
    dev = 'cuda'; torch.manual_seed(seed); env = TaskEnv(task, N, threads, seed=seed, cfg=cfg); net = Policy().to(dev); lr = 5e-4
    if init: net.load_state_dict(torch.load(init, map_location=dev)['net']); net.ls.data.clamp_(min=-1.8); lr = 1e-4
    opt = torch.optim.Adam(net.parameters(), lr); eo = torch.optim.Adam(net.est.parameters(), 1e-3)
    main = [p for n, p in net.named_parameters() if not n.startswith('est')]
    mi = torch.tensor(np.concatenate([MIR_I + OBS1 * k for k in range(HIST)]), device=dev); ms = torch.tensor(np.tile(MIR_S, HIST), device=dev, dtype=torch.float32)
    ai = torch.tensor([3, 4, 5, 0, 1, 2], device=dev); th = lambda x: torch.as_tensor(x, device=dev)
    its = int(steps * 1e6 / N / T); t0 = time.time(); ep = []; gam, lam = .99, .95; os.makedirs(RUNS, exist_ok=True)
    save = lambda: torch.save({'net': net.state_dict(), 'task': task, 'cfg': env.c, 'hist': HIST}, os.path.join(RUNS, out + '.pt')); acc = {}
    env.k, env.kp = (1., .7) if init else (.1, .2)      # a policy that already works keeps its full penalties
    for it in range(its):
        # penalties and pushes grow only while the robots stay up, and shrink again if they start falling
        life = np.mean(ep[-400:]) * DT if ep else 0.; d = 1 / max(1, env.c['ramp'] * its); env.k = float(np.clip(env.k + (d if life > 11 else -d if life < 6 else 0), .1, 1.))
        env.kp = float(np.clip(env.kp + (d if life > 12 and env.k > .5 else -d if life < 9 else 0), .2, 1.))
        B = [[] for _ in range(9)]
        with torch.no_grad():
            for _ in range(T):
                o, x, y = th(env.obs()), th(env.priv()), th(env.target()); mu = net.mean(o); sd = net.ls.exp(); a = mu + sd * torch.randn_like(mu)
                l = (-.5 * ((a - mu) / sd) ** 2 - net.ls).sum(1); val = net.v(x)[:, 0]; r, dead, to = env.step(a.cpu().numpy()); r = th(r)
                for k, q in env.R.items(): acc[k] = acc.get(k, 0) + q.mean()
                acc['clip%'] = acc.get('clip%', 0) + 100 * env.clip
                if to.any(): r = r + gam * th(to & ~dead).float() * net.v(th(env.priv()))[:, 0]
                done = dead | to; ep += env.t[done].tolist(); env.reset(done)
                for b, q in zip(B, (o, x, a, l, r, th(done).float(), val, mu, y)): b.append(q)
            O, X, A, L, R, D, V, MU, Y = B; nv = net.v(th(env.priv()))[:, 0]; G = []; ad = 0
            for k in reversed(range(T)):
                de = R[k] + gam * nv * (1 - D[k]) - V[k]; ad = de + gam * lam * (1 - D[k]) * ad; nv = V[k]; G.insert(0, ad)
            rm = torch.stack(R).mean().item() / .05
            O, X, A, L, G, V, MU, Y = [torch.cat(q) for q in (O, X, A, L, G, V, MU, Y)]; Rt = G + V; G = (G - G.mean()) / (G.std() + 1e-8); sd0 = net.ls.exp().clone()
        for _ in range(4):
            for ix in torch.randperm(N * T, device=dev).chunk(4):
                o = O[ix]; mo = o[:, mi] * ms; mu = net.mean(o); mm = net.mean(mo)[:, ai]; sd = net.ls.exp()
                ra = lambda u: ((-.5 * ((A[ix] - u) / sd) ** 2 - net.ls).sum(1) - L[ix]).exp()
                sur = lambda q: -torch.min(q * G[ix], q.clamp(.8, 1.2) * G[ix]).mean(); pl = .5 * (sur(ra(mu)) + sur(ra(mm))) if env.c['aug'] else sur(ra(mu)); vl = ((net.v(X[ix])[:, 0] - Rt[ix]) ** 2).mean()
                sym = ((mm - mu) ** 2).mean(); loss = pl + vl - .004 * net.ls.sum() + env.c['sym'] * sym
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(main, 1.); opt.step()
                with torch.no_grad(): net.ls.clamp_(-2.3, .2)
            with torch.no_grad():
                mu = net.mean(O[:20000]); sd = net.ls.exp(); kl = ((sd / sd0).log() + (sd0 ** 2 + (mu - MU[:20000]) ** 2) / (2 * sd ** 2) - .5).sum(1).mean().item()
            lr = max(1e-5, lr / 1.5) if kl > .02 else min(1e-3, lr * 1.3) if kl < .005 else lr
            for g in opt.param_groups: g['lr'] = lr
        for ix in torch.randperm(N * T, device=dev).chunk(4):                   # estimator: plain regression on the same data
            el = ((net.est(O[ix]) - Y[ix]) ** 2).mean(); eo.zero_grad(); el.backward(); eo.step()
        if not np.isfinite(rm): raise RuntimeError('reward is not finite, last saved policy kept')
        if it % 40 == 39 or it == its - 1:
            n = T * (40 if it % 40 == 39 else its % 40)
            print(f'{out} {it+1}/{its} {time.time()-t0:.0f}s rew {rm:.2f} life {np.mean(ep[-400:])*DT if ep else 20:.1f}s ramp {env.k:.2f} push {env.kp*env.push:.2f} std {net.ls.exp().mean().item():.2f} lr {lr:.0e} est {el.item():.3f} |', ' '.join('%s:%.2f' % (k, x / n) for k, x in acc.items()), flush=True); acc = {}; save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('task', choices=['stand', 'walk', 'both']); p.add_argument('robot', nargs='?'); p.add_argument('--steps', type=float, default=60); p.add_argument('--threads', type=int, default=12)
    p.add_argument('--out'); p.add_argument('--init'); p.add_argument('--seed', type=int, default=0); p.add_argument('--set', nargs='*', default=[])
    sys.argv = [x for x in sys.argv if x != 'twin']; a = p.parse_args(); c = {k: float(v) for k, v in (x.split('=') for x in a.set)}
    bad = set(c) - set(CFG)
    if bad: p.error(f'unknown setting {sorted(bad)}; choose from {sorted(CFG)}')
    print('settings', json.dumps({**CFG, **c}), flush=True); train(a.task, a.steps, a.threads, a.out or a.task, a.init, c, seed=a.seed)
