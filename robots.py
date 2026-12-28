"""MuJoCo models of two 6-servo bipeds, both driven by Feetech STS3215 (7.4 V) servos.

tron : LimX TRON1 point-foot geometry at 55 %   (thigh = shin = 165 mm)
bolt : ODRI Bolt geometry at 82.5 %             (thigh = shin = 165 mm)

Joint positions come from the published models. Masses are ESTIMATES for a printed build.
Servo: 19.5 kg.cm stall, 52 rpm no load, 5 kg.cm rated, 55 g (Feetech / Waveshare / DFRobot listings).
"""
import math, os, sys
import mujoco

STALL = 19.5 * 0.0980665          # N.m
W0 = 52 * 2 * math.pi / 60        # rad/s, no-load speed
RATED = 5.0 * 0.0980665           # N.m, continuous
KP = 17.0                         # N.m/rad, assumed stiffness of the servo's position loop
DAMP = STALL / W0                 # back-EMF: available torque falls to zero at W0
SERVO = 0.055                     # kg
LINK = 0.165
JOINTS = ['L_roll', 'L_pitch', 'L_knee', 'R_roll', 'R_pitch', 'R_knee']

SPEC = {
    'tron': dict(
        hip=(0.030558, 0.05775, -0.14311), pitch=(-0.04235, 0.011275, 0),
        knee=(-0.0825, -0.011275, -0.1428955), foot=(0.0825, 0, -0.1428955), r=0.0176,
        z0=(-math.pi / 6, math.pi / 6), sign=1, bend=0.95,
        # name: list of (mass, position, box half sizes)
        base=[(0.20, (0.013, 0, -0.095), (0.05, 0.045, 0.012)), (0.20, (0.013, 0, -0.115), (0.06, 0.055, 0.03)),
              (SERVO, (0.045, 0.05775, -0.143), (0.0205, 0.0225, 0.0125)), (SERVO, (0.045, -0.05775, -0.143), (0.0205, 0.0225, 0.0125))],
        rollm=[(SERVO, (-0.042, 0.026, 0), (0.0225, 0.0205, 0.0125)), (0.05, (-0.035, 0.02, 0), (0.03, 0.028, 0.028))],
        thigh=[(SERVO, (0, -0.036, 0), (0.0225, 0.0205, 0.0125)), (0.045, (0, -0.02, 0), (0.028, 0.03, 0.028))], thigh_rod=0.055,
        shin=0.045, footm=0.02),
    'bolt': dict(
        hip=(0, 0.05247, 0), pitch=(0, 0.0119625, -0.031845),
        knee=(0, 0.030855, -0.165), foot=(0, 0.0066, -0.165), r=0.0165,
        z0=(0, 0), sign=1, bend=0.95,
        base=[(0.20, (0, 0, 0.012), (0.05, 0.03, 0.012)), (0.15, (0, 0, 0), (0.07, 0.05, 0.02)),
              (SERVO, (0, 0.035, 0), (0.0205, 0.0125, 0.0225)), (SERVO, (0, -0.035, 0), (0.0205, 0.0125, 0.0225))],
        rollm=[(SERVO, (0.0, 0.0, -0.03), (0.0225, 0.0205, 0.0125)), (0.035, (0, 0, -0.02), (0.025, 0.02, 0.025))],
        thigh=[(SERVO, (0, 0.022, -0.04), (0.0125, 0.0205, 0.0225))], thigh_rod=0.06,
        shin=0.04, footm=0.015),
    'twin': dict(r=0.009),        # everything else comes from mini_tron/mini_tron.xml
}


TWIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mini_tron', 'mini_tron.xml')      # the printed twin-plate robot, 12 V servos
if 'twin' in sys.argv: STALL, W0, RATED = 30 * 0.0980665, 45 * 2 * math.pi / 60, 10 * 0.0980665       # 12 V, 30 kg.cm version


def twin_key(): return mujoco.MjModel.from_xml_path(TWIN).key_qpos[0]


def default_pose(name, bend=None):
    """joint angles with the foot under the hip pitch axis and the leg `bend` x full length"""
    if name == 'twin': return twin_key()[7:10].tolist()
    s = SPEC[name]
    a = math.acos(bend or s['bend'])
    # absolute angles: + = leg swung backwards (rotation about +y). knee behind, as in both published poses
    th, sh = (a, -a) if s['sign'] > 0 else (-a, a)
    return [0.0, th + s['z0'][0], (sh - th) + s['z0'][1] - s['z0'][0]]


def leg_height(name, bend=None):
    if name == 'twin': return float(twin_key()[2])
    s = SPEC[name]
    return 2 * s.get('link', LINK) * (bend or s['bend']) - s['hip'][2] - s['pitch'][2] + s['r']


def xml(name, floor=True):
    s = SPEC[name]
    v = lambda t: ' '.join(f'{x:.6g}' for x in t)
    box = lambda b: ''.join(f'<geom type="box" mass="{m}" pos="{v(p)}" size="{v(h)}" class="body"/>' for m, p, h in b)
    legs = ''
    q0 = default_pose(name)
    for side, q in (('L', 1), ('R', -1)):
        mir = lambda p: (p[0], q * p[1], p[2])
        mb = lambda bs: [(m, mir(p), h) for m, p, h in bs]
        kn, ft = mir(s['knee']), mir(s['foot'])
        c = lambda a, b, t: tuple(x + (y - x) * t for x, y in zip(a, b))
        o = (0, 0, 0)
        legs += f'''
    <body name="{side}_roll" pos="{v(mir(s['hip']))}">
      <joint name="{side}_roll" axis="{q} 0 0" range="-{s.get('inward', 0.45)} 0.7"/>{box(mb(s['rollm']))}
      <body name="{side}_pitch" pos="{v(mir(s['pitch']))}">
        <joint name="{side}_pitch" axis="0 1 0" range="{q0[1]-1.0:.4f} {q0[1]+1.0:.4f}"/>{box(mb(s['thigh']))}
        <geom type="capsule" mass="{s['thigh_rod']}" size="0.014" fromto="{v(c(o, kn, .2))} {v(c(o, kn, .92))}" class="body"/>
        <body name="{side}_knee" pos="{v(kn)}">
          <joint name="{side}_knee" axis="0 1 0" range="{q0[2]-(0.55 if s['sign']<0 else 0.95):.4f} {q0[2]+(0.95 if s['sign']<0 else 0.55):.4f}"/>
          <geom name="{side}_shin" type="capsule" mass="{s['shin']}" size="0.010" fromto="{v(c(o, ft, .05))} {v(c(o, ft, .85))}" class="body"/>
          <geom name="{side}_foot" type="sphere" mass="{s['footm']}" size="{s['r']}" pos="{v(ft)}" class="foot"/>
          <site name="{side}_foot" pos="{v(ft)}" size="{s['r']*1.15}" type="sphere"/>
        </body>
      </body>
    </body>'''
    act = ''.join(f'<general name="{j}" joint="{j}" gainprm="{KP}" biastype="affine" biasprm="0 -{KP} 0" forcerange="-{STALL:.4f} {STALL:.4f}"/>' for j in JOINTS)
    sens = '<gyro site="imu"/><velocimeter site="imu"/>' + ''.join(f'<framepos objtype="site" objname="{x}_foot"/>' for x in 'LR') + \
        ''.join(f'<framelinvel objtype="site" objname="{x}_foot"/>' for x in 'LR') + ''.join(f'<touch site="{x}_foot"/>' for x in 'LR') + \
        ''.join(f'<jointactuatorfrc joint="{j}"/>' for j in JOINTS)
    return f'''<mujoco model="{name}"><compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" iterations="6" ls_iterations="10"/>
  <default><joint damping="{DAMP:.4f}" armature="0.012" frictionloss="0.05"/><geom condim="3" friction="0.8 0.005 0.0001"/>
    <default class="body"><geom contype="0" conaffinity="0" rgba=".25 .26 .3 1"/></default>
    <default class="foot"><geom contype="1" conaffinity="1" solref="0.012 1" rgba=".1 .1 .1 1"/></default></default>
  <worldbody><light pos="0 0 3"/><geom name="floor" type="plane" size="0 0 .1" conaffinity="1" contype="1" rgba=".8 .8 .8 1"/>
   <body name="base" pos="0 0 {leg_height(name):.4f}"><freejoint/><site name="imu"/>{box(s['base'])}{legs}
   </body></worldbody>
  <contact><pair geom1="L_shin" geom2="R_shin"/><pair geom1="L_shin" geom2="R_foot"/><pair geom1="R_shin" geom2="L_foot"/></contact>
  <actuator>{act}</actuator><sensor>{sens}</sensor></mujoco>'''


def model(name):
    if name == 'twin': return mujoco.MjModel.from_xml_path(TWIN)
    return mujoco.MjModel.from_xml_string(xml(name))


if __name__ == '__main__':
    import numpy as np
    for n in SPEC:
        if n == 'twin' and 'twin' not in sys.argv: continue
        m = model(n)
        d = mujoco.MjData(m)
        d.qpos[7:] = default_pose(n) * 2
        mujoco.mj_forward(m, d)
        print(n, 'mass %.3f kg' % m.body_mass.sum(), 'CoM', d.subtree_com[1].round(4), 'feet', d.site('L_foot').xpos.round(4), d.site('R_foot').xpos.round(4), 'base z', d.qpos[2].round(3))
