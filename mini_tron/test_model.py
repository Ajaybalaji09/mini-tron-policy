"""Checks and first tests of mini_tron.xml.   python3 test_model.py            all checks, no window
                                            python3 test_model.py view       window: robot on a stand, move the joints with the sliders on the right
                                            python3 test_model.py hang       window: robot hanging on its safety rope, feet off the floor
                                            python3 test_model.py log        writes hang_log.csv: a 20 degree move of every joint while hanging, to compare with the real robot
                                            python3 test_model.py free       window: robot free on the floor (falls over without a balance controller)"""
import os, sys, math, tempfile
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); XML = HERE + '/mini_tron.xml'; G = 9.81; RATED = .981; deg = np.degrees


def load(base=None):
    """base: None free, '' fixed in the air, or the xml of another joint for the base"""
    s = open(XML).read().replace('meshdir="meshes"', f'meshdir="{HERE}/meshes"')
    if base is not None: s = s.replace('<freejoint/>', base); i, j = s.find('<keyframe>'), s.find('</keyframe>'); s = s[:i] + s[j + 11:]
    return mujoco.MjModel.from_xml_string(s)


def rope(eye='middle', top=1.0, length=.45, k=15000., free_from=None):
    """free robot on a rope: hook height, rope length (m) and stiffness (N/m).  15000 = thin cord, 500 = elastic cord"""
    s = open(XML).read().replace('meshdir="meshes"', f'meshdir="{HERE}/meshes"'); x = float(s.split(f'name="hook_{eye}" pos="')[1].split()[0])
    s = s.replace('<worldbody>', f'<worldbody><site name="top" pos="{x} 0 {top}" size=".006" rgba=".2 .2 .2 1"/>').replace('<actuator>', f'<tendon><spatial name="rope" limited="true" range="0 {length}" solreflimit="-{k} -{.1 * math.sqrt(k)}" width=".0015" rgba=".9 .5 .1 1"><site site="top"/><site site="hook_{eye}"/></spatial></tendon><actuator>', 1)
    return mujoco.MjModel.from_xml_string(s)


def hanging(eye='middle', knee=None, **kw):
    m = rope(eye, **kw); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); z = m.site('hook_' + eye).pos[2]; d.qpos[2] = kw.get('top', 1.) - kw.get('length', .45) - z
    if knee is not None: d.qpos[7:] = [0, knee / 2, knee] * 2
    d.ctrl[:] = d.qpos[7:]; mujoco.mj_forward(m, d); return m, d


def pitch(d): w, x, y, z = d.qpos[3:7]; return deg(math.asin(2 * (w * y - z * x)))


def log():
    """hanging robot: each joint moves 20 degrees and back; the same file can be recorded on the real robot"""
    m, d = hanging(); m.dof_damping[:6] = [0, 0, 0, .02, .02, .02]; n = [m.actuator(i).name for i in range(6)]; q0 = d.ctrl.copy(); rows = []
    for _ in range(2000): mujoco.mj_step(m, d)
    t0 = d.time
    for i in range(6):
        for goal in (.35, 0.):
            d.ctrl[i] = q0[i] + goal
            for k in range(250):
                mujoco.mj_step(m, d)
                if k % 5 == 4: rows.append([d.time - t0, *deg(d.ctrl), *deg(d.qpos[7:]), *d.actuator_force])
    h = 'time_s,' + ','.join(f'{j}_{u}' for u in ('target_deg', 'angle_deg', 'torque_Nm') for j in n); np.savetxt(HERE + '/hang_log.csv', rows, delimiter=',', header=h, comments='', fmt='%.4f'); print('wrote', HERE + '/hang_log.csv', len(rows), 'rows, 50 per second')


def full(m, F, d):
    """joint mass matrix, column by column (works with every MuJoCo version)"""
    for i in range(m.nv):
        e = np.zeros((1, m.nv)); e[0, i] = 1; r = np.zeros(m.nv); mujoco.mj_mulM(m, d, r, e[0]); F[:, i] = r


def main():
    m = load(); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); q = m.key_qpos[0][7:10]; h = m.key_qpos[0][2]
    print(f'1 weight {m.body_mass.sum():.3f} kg | stand: roll shafts {h * 1e3:.0f} mm up, centre of mass {d.subtree_com[1].round(3)} m, feet {d.site("L_foot").xpos.round(3)} {d.site("R_foot").xpos.round(3)}')
    # 2 URDF against MJCF with the base fixed: same mass matrix and gravity torque in random poses
    a = load(''); u = mujoco.MjSpec.from_file(HERE + '/mini_tron.urdf'); u.meshdir = HERE + '/meshes'; u.compiler.fusestatic = False; b = u.compile(); da, db = mujoco.MjData(a), mujoco.MjData(b); r = np.random.default_rng(0); e = 0
    jb = [b.jnt_qposadr[mujoco.mj_name2id(b, mujoco.mjtObj.mjOBJ_JOINT, a.joint(i).name)] for i in range(6)]; a.dof_armature[:] = 0; b.dof_armature[:] = 0
    for _ in range(50):
        x = r.uniform(a.jnt_range[:, 0], a.jnt_range[:, 1]); da.qpos[:] = x; db.qpos[jb] = x; A, B = np.zeros((6, 6)), np.zeros((b.nv, b.nv))
        for M, D, F in ((a, da, A), (b, db, B)): mujoco.mj_forward(M, D); full(M, F, D)
        e = max(e, np.abs(B[np.ix_(jb, jb)] - A).max() / np.abs(A).max(), np.abs(db.qfrc_bias[jb] - da.qfrc_bias).max() / 1.)
    print(f'2 URDF and MuJoCo model differ by at most {e * 100:.2f} % (mass matrix, gravity torque)'); assert e < .01
    # 3 step of 20 degrees on each joint, base fixed in the air
    m3 = load(''); d3 = mujoco.MjData(m3); out = []
    for i in range(3):
        mujoco.mj_resetData(m3, d3); d3.qpos[:] = list(q) * 2; d3.ctrl[:] = d3.qpos; mujoco.mj_forward(m3, d3)
        for _ in range(500): mujoco.mj_step(m3, d3)
        s0 = d3.qpos[i]; d3.ctrl[i] += .35; tr = []
        for _ in range(250): mujoco.mj_step(m3, d3); tr.append(d3.qpos[i] - s0)
        t = np.array(tr); out.append(f"{('roll', 'hip', 'knee')[i]} 90 % after {(np.argmax(t > .315) + 1) * 4} ms, overshoot {max(0, deg(t.max() - .35)):.1f} deg, ends {deg(t[-1]):.1f} deg")
    print('3 step of 20 deg:', ' | '.join(out))
    # 4 slow squat, base on a vertical rail: torque needed on two legs and on one
    m4 = load('<joint name="rail" type="slide" axis="0 0 1" damping="0" armature="0" frictionloss="0"/>'); print('4 holding still, knee torque needed (motor can hold %.2f N m for long):' % RATED)
    for legs in (2, 1):
        r_ = []
        for k in (20, 35, 50, 70, 90):
            d4 = mujoco.MjData(m4); kn = math.radians(k); th = kn / 2; d4.qpos[1:] = [0, th, kn] * 2; mujoco.mj_forward(m4, d4); d4.qpos[0] -= d4.site('L_foot').xpos[2] - .0088; d4.ctrl[:] = d4.qpos[1:]
            if legs == 1: d4.qpos[6] = d4.ctrl[5] = math.radians(100)
            for _ in range(1500): mujoco.mj_step(m4, d4)
            r_.append(f'{k} deg {abs(d4.actuator_force[2]):.2f}')
        print(f'   {legs} leg(s):', ', '.join(r_))
    # 5 drop on both feet, on the rail
    for hgt in (.03, .06, .10):
        d4 = mujoco.MjData(m4); d4.qpos[1:] = [0, q[1], q[2]] * 2; mujoco.mj_forward(m4, d4); d4.qpos[0] -= d4.site('L_foot').xpos[2] - .009 - hgt; d4.ctrl[:] = d4.qpos[1:]; F = T = 0; body = 0
        for _ in range(400):
            mujoco.mj_step(m4, d4); T = max(T, np.abs(d4.actuator_force).max()); f = 0
            for i in range(d4.ncon):
                w = np.zeros(6); mujoco.mj_contactForce(m4, d4, i, w); f += w[0]; body |= not any('foot' in (m4.geom(g).name or '') for g in d4.contact[i].geom)
            F = max(F, f)
        print(f'5 drop from {hgt * 100:.0f} cm: ground force {F / (m.body_mass.sum() * G):.1f} x weight (both feet), highest motor torque {T:.2f} of 2.94 N m{", BODY HIT THE GROUND" if body else ""}')
    # 6, 7 hanging on the safety rope: tilt with each eye, then a fall caught by the rope
    for e in ('front', 'middle', 'back'):
        o = []
        for kn in (0., math.radians(35)):
            M, D = hanging(e, kn); M.dof_damping[3:6] = .3
            for _ in range(4000): mujoco.mj_step(M, D)
            o.append(f'{pitch(D):+.1f}')
        print(f'6 hanging on the {e} eye: body tilts {o[0]} deg with straight legs, {o[1]} deg in the standing pose (+ = nose down)')
    for nm, k in (('thin cord', 15000.), ('elastic cord', 500.)):
        o = []
        for slack in (.03, .10):
            M, D = hanging('middle', k=k); D.qpos[2] += slack; F = 0
            for _ in range(500): mujoco.mj_step(M, D); F = max(F, abs(D.efc_force[D.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON]).sum())
            o.append(f'{slack * 100:.0f} cm drop {F / (M.body_mass.sum() * G):.1f} x')
        print(f'7 fall caught by a {nm}: ' + ', '.join(o) + ' body weight on the hook')
    # 8 free on the floor without a balance controller
    mujoco.mj_resetDataKeyframe(m, d, 0); d.qvel[0] = .02
    while d.time < 10 and d.qpos[2] > .7 * h: mujoco.mj_step(m, d)
    print(f'8 free standing, motors only holding the pose, tiny push: {"falls after %.1f s, as expected on point feet" % d.time if d.time < 10 else "stands 10 s"}')


if __name__ == '__main__':
    if len(sys.argv) == 1: main()
    elif sys.argv[1] == 'log': log()
    else:
        import mujoco.viewer
        m = load('' if sys.argv[1] == 'view' else None); d = mujoco.MjData(m)
        if sys.argv[1] == 'hang': m, d = hanging(); m.dof_damping[3:6] = .02
        elif m.nkey: mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.viewer.launch(m, d)
