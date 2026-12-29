"""Watch a policy from train_tasks.py on the measured servo model.

python3 play_tasks.py runs/walk.pt [forward m/s] [sideways m/s] [turn rad/s]     window; 0 0 0 stands still (or steps on the spot for a walk-only policy)
python3 play_tasks.py runs/both.pt 0.2 0 0 out.gif                               no window: saves a 10 s clip (.gif) or six pictures side by side (.png)"""
import sys, os, time
f, rest = sys.argv[1], sys.argv[2:]; img = rest[-1] if rest and rest[-1].endswith(('.png', '.gif')) else None; cmd = [float(x) for x in rest if x != img] or [.2, 0, 0]; cmd += [0] * (3 - len(cmd))
sys.argv.append('twin')
if img: os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, mujoco
import train_tasks as tt
from evaluate_tasks import load

act, task, cfg = load(f); e = tt.TaskEnv('walk', 1, 1, randomize=False, cfg=dict(period=cfg.get('period', .5))); m = mujoco.MjModel.from_xml_path(tt.robots.TWIN); d = mujoco.MjData(m)      # full model with meshes, only for the picture
e.new_cmd = lambda i: None; n = 0


def start():
    """a combined policy starts with its step clock running and settles into standing after 1 s; from a dead stop about 5 % of robots fall"""
    global n; n = 0; e.stand[:] = not any(cmd) and task == 'stand'; e.pend[:] = False


def step():
    global n; n += 1
    if n == 50 and not any(cmd) and task == 'both': e.pend[:] = True
    e.cmd[:] = cmd; _, dead, _ = e.step(act(e)); e.t[:] = 1; d.qpos[:] = e.S[0, 1:14]; d.qvel[:] = e.S[0, 14:26]; mujoco.mj_forward(m, d); return bool(dead[0])


start()
if img:
    from PIL import Image
    gif = img.endswith('.gif'); r = mujoco.Renderer(m, 520, 640 if gif else 420); c = mujoco.MjvCamera(); c.distance = 1.1 if gif else .95; c.azimuth = 125; c.elevation = -10; out = []
    for k in range(500 if gif else 230):
        if step(): print('fell after %.1f s' % (k * tt.DT)); break
        if k % 2 == 0 if gif else (k >= 200 and k % 5 == 0): c.lookat[:] = [d.qpos[0], d.qpos[1], .2]; r.update_scene(d, c); out.append(Image.fromarray(r.render()))
    if gif: out[0].save(img, save_all=True, append_images=out[1:], duration=40, loop=0)
    else: Image.fromarray(np.hstack([np.array(x) for x in out])).save(img)
    print('saved', img, '| moved %.2f m' % np.hypot(*d.qpos[:2]), flush=True); os._exit(0)
import mujoco.viewer
with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.distance = 1.2; v.cam.elevation = -12
    while v.is_running():
        t = time.time()
        if step(): print('fell, starting again'); e.reset(np.ones(1, bool)); start()
        v.cam.lookat[:] = [d.qpos[0], d.qpos[1], .2]; v.sync(); time.sleep(max(0, tt.DT - (time.time() - t)))
