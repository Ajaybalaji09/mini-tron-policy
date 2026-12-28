"""Test a trained controller and record a run.  python3 evaluate.py twin|tron|bolt [threads]
Writes results_<robot>.json (numbers) and run_<robot>.json (a recording for the 3D viewer)."""
import sys, json, os
import numpy as np, torch
import robots
from train import Env, Net, OBS1, HIST, DT

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    net = Net(OBS1 * HIST, OBS1 * HIST + 8)
    net.load_state_dict(torch.load(os.path.join(HERE, f'{name}_policy.pt'), map_location='cpu')['net'])
    return net.pi.eval()


def act(pi, e):
    with torch.no_grad(): return pi(torch.from_numpy(e.obs())).numpy()


def trial(name, pi, cmd, n=256, secs=20, kick=None, threads=8, seed=5, push=0.0):
    """n robots with random mass, friction, battery sag, sensor noise and delay. No resets: a fall counts once."""
    e = Env(name, n, threads, seed=seed); e.push = push
    alive = np.ones(n, bool); st = int(secs / DT); T2 = np.zeros((n, 6)); pk = np.zeros((n, 6)); sat = np.zeros(6); x = []; w = []; c = 0
    for k in range(st):
        e.cmd[:] = cmd
        if kick is not None and k == 200:
            a = e.rng.uniform(0, 2 * np.pi, n); e.S[:, 14] += kick * np.cos(a); e.S[:, 15] += kick * np.sin(a)
        _, dead, _ = e.step(act(pi, e)); alive &= ~dead; e.t[:] = 1
        if (~alive).any():                       # park fallen robots in a valid state so they do not disturb the batch
            e.S[~alive, 1:] = np.concatenate([[0, 0, 1, 1, 0, 0, 0], e.q0, np.zeros(12)]); e.act[~alive] = 0
        if k > 100:
            t = e.tau; T2 += (t ** 2).mean(1) * alive[:, None]; pk = np.maximum(pk, np.abs(t).max(1) * alive[:, None])
            sat += (np.abs(t[alive]) > .95 * robots.STALL * .78).mean((0, 1)) if alive.any() else 0; c += 1
            x.append(np.where(alive[:, None], e.sens[:, 3:5], np.nan)); w.append(np.where(alive, e.S[:, 19], np.nan))
    ok = alive; rms = np.sqrt(T2[ok] / c) if ok.any() else np.full((1, 6), np.nan)
    r = rms.mean(0).reshape(2, 3).mean(0); p = np.median(pk[ok], 0).reshape(2, 3).max(0) if ok.any() else [np.nan] * 3
    v = np.nanmean(np.array(x), 0)[ok].mean(0) if ok.any() else [np.nan] * 2
    return dict(cmd=list(map(float, cmd)), survive=float(alive.mean()), vx=float(v[0]), vy=float(v[1]), yaw=float(np.nanmean(np.array(w), 0)[ok].mean()) if ok.any() else None,
                rms=[float(q) for q in r], peak=[float(q) for q in p])


def record(name, pi):
    """one nominal robot (still with sensor noise off) following a script, one push at 14 s"""
    e = Env(name, 1, 1, randomize=False); S = []; M = []
    plan = [(0, (0, 0, 0)), (4, (.25, 0, 0)), (11, (0, 0, 0)), (16, (0, 0, .5)), (21, (.2, 0, 0)), (25, (0, 0, 0))]
    for k in range(int(27 / DT)):
        t = k * DT; e.cmd[:] = [c for s, c in plan if s <= t][-1]
        if k == int(13 / DT): e.S[:, 15] += .3
        _, dead, _ = e.step(act(pi, e)); e.t[:] = 1
        S.append(np.concatenate([e.S[0, 1:14]]).round(4).tolist()); M.append(np.abs(e.tau[0]).mean(0).round(3).tolist())
        if dead[0]: print(name, 'recorded robot fell at', t); break
    return dict(name=name, dt=DT, q=S, tau=M, plan=plan, push=13)


if __name__ == '__main__':
    name = sys.argv[1]; th = int(sys.argv[2]) if len(sys.argv) > 2 else 8; pi = load(name); out = {}
    for k, c in dict(stand=(0, 0, 0), walk=(.15, 0, 0), fast=(.3, 0, 0), back=(-.1, 0, 0), side=(0, .1, 0), turn=(0, 0, .5)).items(): out[k] = trial(name, pi, c, threads=th)
    for p in (.2, .4, .6): out[f'push{p}'] = trial(name, pi, (0, 0, 0), secs=10, kick=p, threads=th)
    for k, r in out.items(): print(f"{name:5s} {k:8s} stayed up {r['survive']*100:5.1f}%  v=({r['vx']:.3f},{r['vy']:.3f}) yaw {r['yaw'] or 0:.2f}  rms roll/pitch/knee {np.round(r['rms'],2)}  peak {np.round(r['peak'],2)}")
    json.dump(out, open(os.path.join(HERE, f'results_{name}.json'), 'w')); json.dump(record(name, pi), open(os.path.join(HERE, f'run_{name}.json'), 'w'), separators=(',', ':'))
