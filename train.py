"""PPO walking controller for the 6-servo bipeds.  python3 train.py twin|tron|bolt [million_steps] [threads]"""
import sys, time, os
import numpy as np, mujoco, torch, torch.nn as nn
from mujoco import rollout
import robots

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
DT, SUB, PERIOD, HIST = 0.02, 5, 0.50, 5
EFFORT = float(os.environ.get('EFFORT', 1))   # weight on motor torque; stage 1 uses 1, stage 2 (RESUME=1) uses 8
OBS1 = 3 + 3 + 3 + 6 + 6 + 6 + 2
SCALE = np.array([0.25, 0.45, 0.45] * 2)
# left/right mirror for one frame of observation, and for actions
_sw = lambda o: [o + 3, o + 4, o + 5, o, o + 1, o + 2]
MIR_I = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8] + _sw(9) + _sw(15) + _sw(21) + [27, 28])
MIR_S = np.array([-1, 1, -1, 1, -1, 1, 1, -1, -1] + [1] * 18 + [-1, -1.0])


def rot_inv(q, v):
    w, u = q[:, :1], -q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Env:
    def __init__(self, name, n, threads=8, seed=0, randomize=True, variants=96):
        self.name, self.n, self.rng, self.rand = name, n, np.random.default_rng(seed), randomize
        self.q0 = np.array(robots.default_pose(name) * 2)
        self.h0 = robots.leg_height(name)
        self.r = robots.SPEC[name]['r']
        self.models = [self.variant(randomize) for _ in range(variants if randomize else 1)]
        self.ml = [self.models[i % len(self.models)] for i in range(n)] if randomize else self.models[0]
        m = self.models[0]
        self.lo, self.hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
        self.datas = [mujoco.MjData(m) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)
        self.S = np.zeros((n, mujoco.mj_stateSize(m, FULL)))
        self.act = np.zeros((n, 6)); self.act2 = np.zeros((n, 6)); self.tgt = np.tile(self.q0, (n, 1))
        self.cmd = np.zeros((n, 3)); self.phase = np.zeros(n); self.t = np.zeros(n, int); self.delay = np.ones(n, int)
        self.hist = np.zeros((n, HIST, OBS1)); self.bias = np.zeros((n, 6)); self.sens = np.zeros((n, m.nsensordata))
        self.push = 0.35 if randomize else 0.0
        self.air = np.zeros((n, 2))
        self.reset(np.ones(n, bool))

    def variant(self, rnd):
        m = robots.model(self.name)
        if rnd:
            u = self.rng.uniform
            m.body_mass[1:] *= u(.85, 1.2, m.nbody - 1); m.body_inertia[1:] *= u(.85, 1.2)
            m.body_ipos[1] += u(-.012, .012, 3)
            m.actuator_gainprm[:, 0] *= u(.75, 1.25); m.actuator_biasprm[:, 1] = -m.actuator_gainprm[:, 0]
            m.actuator_forcerange[:] *= u(.78, 1.03)              # sagging battery
            m.dof_damping[6:] *= u(.85, 1.25); m.dof_frictionloss[6:] = u(.02, .12); m.dof_armature[6:] *= u(.8, 1.3)
            m.geom_friction[:, 0] = u(.5, 1.1)
        return m

    def new_cmd(self, i):
        k, u = len(i), self.rng.uniform
        c = np.stack([u(-.12, .32, k), u(-.1, .1, k), u(-.6, .6, k)], 1)
        z = self.rng.random(k); c[z < .2] = 0; c[(z >= .2) & (z < .5), 1:] = 0
        self.cmd[i] = c

    def reset(self, mask):
        i = np.flatnonzero(mask); k = len(i)
        if not k: return
        u = self.rng.uniform; q = np.zeros((k, 13)); v = np.zeros((k, 12)); s = 1. if self.rand else 0.
        q[:, 2] = self.h0 + .004
        e = u(-.06, .06, (k, 2)) * s; q[:, 3] = 1; q[:, 4:6] = e / 2; q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        q[:, 7:] = self.q0 + u(-.08, .08, (k, 6)) * s; v[:, :3] = u(-.15, .15, (k, 3)) * s
        self.S[i] = 0; self.S[i, 1:14] = q; self.S[i, 14:26] = v
        self.act[i] = self.act2[i] = 0; self.tgt[i] = self.q0; self.t[i] = 0; self.air[i] = 0
        self.phase[i] = np.where(self.rng.random(k) < .5, 0, .5) if self.rand else 0
        self.delay[i] = self.rng.integers(0, 4, k) if self.rand else 1
        self.bias[i] = u(-.03, .03, (k, 6)) * s
        self.new_cmd(i); self.sens[i] = 0
        o = self.frame()[i]; self.hist[i] = o[:, None]

    def frame(self):
        q, v = self.S[:, 1:14], self.S[:, 14:26]
        g = rot_inv(q[:, 3:7], np.tile([0., 0., -1.], (self.n, 1)))
        self.g = g; n = self.rng.normal if self.rand else (lambda a, b, s: 0.)
        p = 2 * np.pi * self.phase[:, None]
        return np.concatenate([v[:, 3:6] * .25 + n(0, .04, (self.n, 3)), g + n(0, .025, (self.n, 3)), self.cmd * [3, 3, 1],
                               q[:, 7:] - self.q0 + self.bias + n(0, .008, (self.n, 6)), v[:, 6:] * .1 + n(0, .05, (self.n, 6)),
                               self.act, np.sin(p), np.cos(p)], 1)

    def obs(self): return self.hist.reshape(self.n, -1).astype(np.float32)

    def priv(self):
        s = self.sens
        return np.concatenate([self.obs(), s[:, 3:6] * 2, self.S[:, 3:4] * 5, (s[:, [8, 11]] - self.r) * 10, s[:, 18:20] * .05], 1).astype(np.float32)

    def step(self, a):
        a = np.clip(a, -2.5, 2.5)
        new = np.clip(self.q0 + a * SCALE, self.lo, self.hi)
        k = np.arange(SUB)[None, :, None]
        ctrl = np.where(k < self.delay[:, None, None], self.tgt[:, None], new[:, None])
        st, se = self.pool.rollout(self.ml, self.datas, self.S, ctrl)
        self.S = np.array(st[:, -1]); self.sens = np.array(se[:, -1]); touch = se[:, :, 18:20].mean(1); tau = se[:, :, 20:26]
        self.tau, self.touch = np.array(tau), touch
        self.tgt = new; self.t += 1; self.phase = (self.phase + DT / PERIOD) % 1
        fr = self.frame(); s = self.sens; q, v = self.S[:, 1:14], self.S[:, 14:26]
        vb = s[:, 3:6]; con = touch > .3; self.con = con
        # expected contact: left foot swings during the first half of the cycle, right during the second
        ph = np.stack([self.phase, (self.phase + .5) % 1], 1); sw = np.clip(np.sin(2 * np.pi * ph), 0, 1); want = ph >= .5
        fz = s[:, [8, 11]] - self.r; fv = np.linalg.norm(s[:, 12:18].reshape(-1, 2, 3)[:, :, :2], axis=2)
        t2 = (tau ** 2).mean(1)
        g2 = (self.g[:, :2] ** 2).sum(1)
        R = dict(
            vel=2.0 * np.exp(-((vb[:, :2] - self.cmd[:, :2]) ** 2).sum(1) / .03), yaw=.5 * np.exp(-(v[:, 5] - self.cmd[:, 2]) ** 2 / .25),
            contact=.6 * (con == want).mean(1), swing=1.0 * np.exp(-((fz - .032 * sw) ** 2).sum(1) / .0006), up=1.0 * np.exp(-g2 / .03), alive=1.0 + 0 * g2,
            vz=-1.0 * vb[:, 2] ** 2, wxy=-.03 * (v[:, 3:5] ** 2).sum(1), height=-6 * np.abs(q[:, 2] - self.h0 + .008),
            slip=-.2 * (con * fv).sum(1), tau=-.025 * EFFORT * t2.sum(1), rated=-.05 * EFFORT * np.clip(np.abs(tau).mean(1) - robots.RATED, 0, None).sum(1),
            jv=-.0008 * (v[:, 6:] ** 2).sum(1), da=-.02 * ((a - self.act) ** 2).sum(1), dda=-.008 * ((a - 2 * self.act + self.act2) ** 2).sum(1),
            roll=-.3 * ((q[:, [7, 10]]) ** 2).sum(1))
        self.R = R; rew = sum(R.values())
        self.act2 = self.act; self.act = a.copy()
        dead = (q[:, 2] < .72 * self.h0) | (self.g[:, 2] > -.72) | ~np.isfinite(self.S).all(1)
        rew = np.where(dead, -2., np.maximum(rew, 0.)) * .05   # floor at 0, otherwise falling quickly is 'cheaper' than trying
        to = self.t >= 1000
        fr[:, 21:27] = self.act
        self.hist = np.concatenate([self.hist[:, 1:], fr[:, None]], 1)
        if self.rand:
            i = np.flatnonzero(self.rng.random(self.n) < 1 / 250); self.new_cmd(i)
            i = np.flatnonzero(self.rng.random(self.n) < 1 / 200); self.S[i, 14:16] += self.rng.uniform(-self.push, self.push, (len(i), 2))
        return rew.astype(np.float32), dead, to


class Net(nn.Module):
    def __init__(self, o, p):
        super().__init__()
        f = lambda i, k: nn.Sequential(nn.Linear(i, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, k))
        self.pi, self.v, self.ls = f(o, 6), f(p, 1), nn.Parameter(torch.full((6,), -.7))
        with torch.no_grad(): self.pi[-1].weight.mul_(.1); self.pi[-1].bias.zero_()


def train(name, msteps=60, threads=7, N=2048, T=24):
    dev = 'cuda'; torch.manual_seed(0); env = Env(name, N, threads)
    po = OBS1 * HIST; pp = po + 8; net = Net(po, pp).to(dev)
    if os.environ.get('RESUME'): net.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'{name}_policy_stage1.pt'), map_location=dev)['net'])
    opt = torch.optim.Adam(net.parameters(), 5e-4); lr = 5e-4
    mi = torch.tensor(np.concatenate([MIR_I + OBS1 * k for k in range(HIST)]), device=dev); ms = torch.tensor(np.tile(MIR_S, HIST), device=dev, dtype=torch.float32)
    ai = torch.tensor([3, 4, 5, 0, 1, 2], device=dev); th = lambda x: torch.as_tensor(x, device=dev)
    its = int(msteps * 1e6 / N / T); t0 = time.time(); ep = []; gam, lam = .99, .95
    for it in range(its):
        O, X, A, L, R, D, Vv, MU = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                o, x = th(env.obs()), th(env.priv()); mu = net.pi(o); sd = net.ls.exp(); a = mu + sd * torch.randn_like(mu)
                l = (-.5 * ((a - mu) / sd) ** 2 - net.ls).sum(1); val = net.v(x)[:, 0]
                r, dead, to = env.step(a.cpu().numpy()); r = th(r)
                if to.any(): r = r + gam * th(to & ~dead).float() * net.v(th(env.priv()))[:, 0]
                done = dead | to; ep += env.t[done].tolist(); env.reset(done)
                for q, y in zip((O, X, A, L, R, D, Vv, MU), (o, x, a, l, r, th(done).float(), val, mu)): q.append(y)
            nv = net.v(th(env.priv()))[:, 0]; G = []; ad = 0
            for k in reversed(range(T)):
                de = R[k] + gam * nv * (1 - D[k]) - Vv[k]; ad = de + gam * lam * (1 - D[k]) * ad; nv = Vv[k]; G.insert(0, ad)
            O, X, A, L, G, Vv, MU = [torch.cat(q) for q in (O, X, A, L, G, Vv, MU)]; Rt = G + Vv; G = (G - G.mean()) / (G.std() + 1e-8); sd0 = net.ls.exp().clone()
        for _ in range(4):
            for ix in torch.randperm(N * T, device=dev).chunk(4):
                mu = net.pi(O[ix]); sd = net.ls.exp(); l = (-.5 * ((A[ix] - mu) / sd) ** 2 - net.ls).sum(1); ra = (l - L[ix]).exp()
                pl = -torch.min(ra * G[ix], ra.clamp(.8, 1.2) * G[ix]).mean(); vl = ((net.v(X[ix])[:, 0] - Rt[ix]) ** 2).mean()
                sym = ((net.pi(O[ix][:, mi] * ms)[:, ai] - mu) ** 2).mean()
                loss = pl + vl - .008 * net.ls.sum() + .5 * sym
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
                with torch.no_grad(): net.ls.clamp_(-1.9 if it > .5 * its else -1.5, .2)
            with torch.no_grad():
                mu = net.pi(O[:20000]); sd = net.ls.exp(); kl = ((sd / sd0).log() + (sd0 ** 2 + (mu - MU[:20000]) ** 2) / (2 * sd ** 2) - .5).sum(1).mean().item()
            lr = max(1e-5, lr / 1.5) if kl > .02 else min(1e-3, lr * 1.3) if kl < .005 else lr
            for g in opt.param_groups: g['lr'] = lr
        if it % 40 == 39 or it == its - 1:
            print(f'{name} {it+1}/{its} {time.time()-t0:.0f}s rew/step {torch.stack(R).mean().item()/.05:.2f} life {np.mean(ep[-400:])*DT if ep else 20:.1f}s std {net.ls.exp().mean().item():.2f} lr {lr:.0e} |', ' '.join('%s:%.2f' % (k, x.mean()) for k, x in env.R.items()), flush=True)
            torch.save({'net': net.state_dict(), 'name': name}, os.path.join(os.path.dirname(os.path.abspath(__file__)), f'{name}_policy.pt'))


if __name__ == '__main__':
    train(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60, int(sys.argv[3]) if len(sys.argv) > 3 else 7)
