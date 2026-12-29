"""Score a policy from train_tasks.py (or the original twin_policy.pt) with the same robots, noise and commands as evaluate.py.

python3 evaluate_tasks.py runs/walk.pt [more.pt ...] [--procs 8] [--hard]

The robots use the measured servo model of train_tasks.py; --old-servo uses the assumed one from mini_tron.xml (as evaluate.py does).
Tests run side by side. --hard adds up to 20 ms delay (the original test stops at 12 ms). Writes <policy>_scores.json next to each policy.
--switch STAND.pt: also test 5 s walking / 5 s standing in turns, with the given policy taking over for standing (use the same file for a combined policy)."""
import sys, os, json, argparse
if 'twin' not in sys.argv: sys.argv.append('twin')
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(k, '1')
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

TESTS = dict(stand=dict(stand=1, secs=60), place={}, walk=dict(cmd=(.15, 0, 0)), fast=dict(cmd=(.3, 0, 0)), back=dict(cmd=(-.1, 0, 0)), side=dict(cmd=(0, .1, 0)), turn=dict(cmd=(0, 0, .5)),
             **{f'stand_push{p}': dict(stand=1, kick=p, secs=10) for p in (.2, .4, .6)}, **{f'push{p}': dict(kick=p, secs=10) for p in (.2, .4, .6)})


def load(path):
    """returns (policy function, make_env, task)"""
    import train_tasks as tt, train
    f = torch.load(path, map_location='cpu'); old = 'task' not in f
    if old: net = train.Net(train.OBS1 * train.HIST, train.OBS1 * train.HIST + 8); net.load_state_dict(f['net']); fn = net.pi
    else: net = tt.Policy(); net.load_state_dict(f['net']); fn = net.mean
    def act(e):
        o = e.obs() if not old else e.hist[:, -train.HIST:].reshape(e.n, -1).astype(np.float32)
        with torch.no_grad(): return fn(torch.from_numpy(o)).numpy()
    return act, f.get('task', 'old'), f.get('cfg', {})


def trial(path, name, cmd=(0, 0, 0), stand=0, kick=None, secs=20, n=256, seed=5, threads=5, hard=False, servo=1, other=None):
    """256 robots with random mass, friction, battery sag, sensor noise and delay. A fall counts once and ends that robot's run."""
    torch.set_num_threads(1); import train_tasks as tt, robots
    act, task, cfg = load(path); e = tt.TaskEnv('stand' if stand else 'walk', n, threads, seed=seed, variants=96, cfg=dict(period=cfg.get('period', .5), period_var=0, servo=servo, tilt=.025 if servo else 0))
    if not hard: e.delay[:] = e.rng.integers(0, 4, n)
    e.push = 0.; e.stand[:] = bool(stand) and task != 'old'; e.pend[:] = False; e.new_cmd = lambda i: None; e.cmd[:] = cmd
    e.hist = np.repeat(e.frame()[:, None], tt.HIST, 1)
    act2 = load(other)[0] if other else None; al = np.ones(n, bool); T2 = np.zeros((n, 6)); c = 0; X = []; W = []; K = []; Z = []; F = []; A = []; lift = np.zeros((n, 2)); peaks = []; lc = np.ones((n, 2), bool); steps = np.zeros(n)
    for k in range(int(secs / tt.DT)):
        e.cmd[:] = cmd
        if other and k % 250 == 0:                 # change between walking and standing; the clock runs on until the swing foot is down
            go = k // 250 % 2 == 0
            if go: e.phase[e.stand] = np.where(e.rng.random(e.stand.sum()) < .5, 0, .5); e.stand[:] = False; e.pend[:] = False
            else: e.pend[:] = True
        if other and not go: e.cmd[:] = 0
        if kick is not None and k == 200: a = e.rng.uniform(0, 2 * np.pi, n); e.S[:, 14] += kick * np.cos(a); e.S[:, 15] += kick * np.sin(a)
        u = act(e)
        if other: u = np.where(e.stand[:, None], act2(e), u)
        _, dead, _ = e.step(u); al &= ~dead; e.t[:] = 1
        if (~al).any(): e.S[~al, 1:] = np.concatenate([[0, 0, 1, 1, 0, 0, 0], e.q0, np.zeros(12)]); e.act[~al] = 0
        con = e.touch > .3; land = con & ~lc
        if k == 100: p0 = e.S[:, 1:3].copy()
        if k > 100:
            c += 1; T2 += (e.tau ** 2).mean(1); steps += land.sum(1); peaks.append(np.where(land & al[:, None], lift, np.nan)); mk = al[:, None]
            X.append(np.where(mk, e.sens[:, 3:5], np.nan)); W.append(np.where(al, e.S[:, 19], np.nan)); K.append(np.where(mk, e.S[:, [10, 13]], np.nan)); Z.append(np.where(al, e.S[:, 3], np.nan))
            A.append(np.where(al, np.abs(e.act - e.act2).mean(1), np.nan)); F.append(np.where(al, con.all(1), np.nan))
        lift = np.where(con, 0, np.maximum(lift, e.fz)); lc = con
    if not al.any(): return name, dict(survive=0.)
    m = lambda q: float(np.nanmean(np.array(q)[:, al])); r = np.sqrt(T2[al] / c); P = np.array(peaks)[:, al]; v = np.nanmean(np.array(X), 0)[al].mean(0)
    return name, dict(survive=float(al.mean()), vx=float(v[0]), vy=float(v[1]), yaw=m(W), rms=r.mean(0).reshape(2, 3).mean(0).tolist(), over=float((r.max(1) > robots.RATED).mean()),
                      knee=float(np.degrees(m(K))), z=m(Z) * 1e3, lift=float(np.nanmedian(P[P > .001]) * 1e3) if (P > .001).any() else 0., steps=float(steps[al].mean() / (c * tt.DT)), both=m(F), jerk=m(A), drift=float(np.linalg.norm(e.S[al, 1:3] - p0[al], axis=1).mean() * 100))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('files', nargs='+'); p.add_argument('--procs', type=int, default=8); p.add_argument('--hard', action='store_true'); p.add_argument('--only', nargs='*'); p.add_argument('--switch'); p.add_argument('--old-servo', action='store_true')
    sys.argv = [x for x in sys.argv if x != 'twin']; a = p.parse_args(); sys.argv.append('twin')
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context('spawn')) as ex:
        jobs = {}
        for f in a.files:
            task = load(f)[1]; keep = [t for t in (a.only or TESTS) if not (task == 'stand' and not TESTS[t].get('stand')) and not (task in ('walk', 'old') and TESTS[t].get('stand'))]
            jobs[f] = [ex.submit(trial, f, t, hard=a.hard, servo=int(not a.old_servo), **TESTS[t]) for t in keep]
            if a.switch: jobs[f] += [ex.submit(trial, f, f'switch {v}', cmd=(v, 0, 0), secs=60, hard=a.hard, other=a.switch) for v in (.1, .2, .3)]
        for f, js in jobs.items():
            out = dict(j.result() for j in js); json.dump(out, open(os.path.splitext(f)[0] + ('_hard' if a.hard else '') + ('_oldservo' if a.old_servo else '') + '_scores.json', 'w'), indent=1) if os.path.basename(f) != 'twin_policy.pt' else None
            print(f'\n{f}\n{"test":14s} stayed up   vx     vy    yaw  | RMS roll hip knee | over limit | knee deg  height  lift mm  steps/s  both feet  jerk  drift cm')
            for t, r in out.items():
                print(f"{t:14s} {r['survive']*100:6.1f}%" + ('' if len(r) == 1 else f"  {r['vx']:6.3f} {r['vy']:6.3f} {r['yaw']:6.3f} | {r['rms'][0]:.2f} {r['rms'][1]:.2f} {r['rms'][2]:.2f}   | {r['over']*100:5.0f}%     | {r['knee']:5.1f}   {r['z']:5.0f}   {r['lift']:5.1f}   {r['steps']:5.2f}    {r['both']*100:4.0f}%    {r['jerk']:.2f}  {r['drift']:5.0f}"))
