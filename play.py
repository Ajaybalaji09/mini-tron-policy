"""Watch a trained controller walk.   python3 play.py twin [forward m/s] [sideways m/s] [turn rad/s]      (default 0.2 0 0)
python3 play.py twin 0.2 0 0 strip.png    no window: six pictures of one walk in one image"""
import sys, time, os
import numpy as np, mujoco
from evaluate import load, act
from train import Env, DT

name = sys.argv[1]; png = sys.argv[-1] if sys.argv[-1].endswith('.png') else None
cmd = [float(x) for x in sys.argv[2:] if not x.endswith('.png')] or [.2, 0, 0]; cmd += [0] * (3 - len(cmd))
pi = load(name); e = Env(name, 1, 1, randomize=False); m = e.models[0]; d = mujoco.MjData(m)


def step():
    e.cmd[:] = cmd; _, dead, _ = e.step(act(pi, e)); e.t[:] = 1; d.qpos[:] = e.S[0, 1:14]; d.qvel[:] = e.S[0, 14:26]; mujoco.mj_forward(m, d)
    return bool(dead[0])


if png:
    from PIL import Image
    r = mujoco.Renderer(m, 520, 420); c = mujoco.MjvCamera(); c.distance = .95; c.azimuth = 125; c.elevation = -10; out = []
    for k in range(200 + 6 * 5):
        if step(): print('fell after %.1f s' % (k * DT), flush=True); break
        if k >= 200 and k % 5 == 0: c.lookat[:] = [d.qpos[0], d.qpos[1], .2]; r.update_scene(d, c); out.append(r.render())
    Image.fromarray(np.hstack(out)).save(png); print('saved', png, '| walked %.2f m' % d.qpos[0], flush=True); os._exit(0)
import mujoco.viewer
with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.distance = 1.2; v.cam.elevation = -12
    while v.is_running():
        t = time.time()
        if step(): print('fell, starting again'); e.reset(np.ones(1, bool))
        v.cam.lookat[:] = [d.qpos[0], d.qpos[1], .2]; v.sync(); time.sleep(max(0, DT - (time.time() - t)))
