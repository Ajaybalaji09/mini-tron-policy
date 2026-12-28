import sys;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mujoco,numpy as np,test_model as t,math
from PIL import Image,ImageDraw,ImageFont
s=open(t.XML).read().replace('meshdir="meshes"',f'meshdir="{t.HERE}/meshes"').replace('contype="1" conaffinity="0" material="grid"/>','contype="1" conaffinity="0" rgba="0 0 0 0"/>').replace('<asset>','<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="32" height="32"/>')
m=mujoco.MjModel.from_xml_string(s);d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d)
W,H=800,1000;m.vis.global_.orthographic=1;E=.50;m.vis.global_.fovy=E;r=mujoco.Renderer(m,H,W);o=mujoco.MjvOption();o.geomgroup[:]=[1,1,1,0,0,0]
F=lambda z,b=0:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'%('-Bold'*b),z)
look=np.array([-.03,0,.205]);BL=(35,90,200);K=(30,32,36);G=(120,124,130)
def view(az):
    c=mujoco.MjvCamera();c.type=0;c.lookat[:]=look;c.distance=2;c.azimuth=az;c.elevation=0;r.scene.flags[0]=0;r.update_scene(d,c,o);r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0;im=Image.fromarray(r.render())
    a=math.radians(az);right=np.array([math.sin(a),-math.cos(a),0]);k=H/E
    return im,lambda p:(W/2+(np.array(p)-look)@right*k,H/2-(p[2]-look[2])*k)
J=lambda n:d.joint(n).xanchor
im1,p1=view(180);im2,p2=view(90)      # front (camera ahead, looking back), side seen from the right (forward is right)
B=Image.new('RGB',(1640,1090),'white')
def dim(g,a,b,txt,side):
    g.line([a,b],fill=G,width=2)
    for q in(a,b):g.line([(q[0]-7,q[1]),(q[0]+7,q[1])] if abs(a[0]-b[0])<abs(a[1]-b[1]) else [(q[0],q[1]-7),(q[0],q[1]+7)],fill=G,width=2)
    c=((a[0]+b[0])/2,(a[1]+b[1])/2);g.text((c[0]+(12 if side=='r' else -12 if side=='l' else 0),c[1]+(8 if side=='b' else 0)),txt,font=F(22),fill=K,anchor={'r':'lm','l':'rm','b':'mt'}[side])
def dot(g,p,txt,at):
    g.ellipse([p[0]-9,p[1]-9,p[0]+9,p[1]+9],fill=BL,outline='white',width=2);g.line([p,at],fill=BL,width=2);g.text((at[0]+(6 if at[0]>p[0] else -6),at[1]),txt,font=F(22,1),fill=BL,anchor='lm' if at[0]>p[0] else 'rm')
g=ImageDraw.Draw(im1);ro,hi,kn,ft=[np.array(x) for x in(J('L_roll'),J('L_hip'),J('L_knee'),d.site('L_foot').xpos)];fr=d.site('R_foot').xpos
print(p1(ro),p1(hi),p1(kn),p1(ft),p2(ro),p2(hi),p2(kn),p2(ft))
q=p1(ro);dot(g,q,'roll',(q[0]-5 if 0 else W/2+20 if q[0]<W/2 else W/2-20,q[1]+75))
y=p1((0,0,0))[1]+14;dim(g,(p1(fr)[0],y),(p1(ft)[0],y),'174 mm between feet','b')
y=p1((0,0,0))[1];x=W-105;dim(g,(x,p1(ro)[1]),(x,y),'327 mm','r')
g2=ImageDraw.Draw(im2);a,b,c,e=p2(ro),p2(J('R_hip')),p2(J('R_knee')),p2(fr)
dot(g2,b,'hip',(b[0]-60,b[1]-110));dot(g2,c,'knee',(c[0]-110,c[1]))
def par(u,v,off):
    n=np.array([v[1]-u[1],-(v[0]-u[0])]);n=n/np.linalg.norm(n)*off;return tuple(np.array(u)+n),tuple(np.array(v)+n)
u,v=par(b,c,-85);dim(g2,u,v,'165 mm','l');sole=p2((fr[0],fr[1],0));u,v=par(c,sole,-75);dim(g2,u,v,'178 mm','l')
g2.line([(560,960),(690,960)],fill=K,width=3);g2.polygon([(690,952),(708,960),(690,968)],fill=K);g2.text((632,935),'forward (x)',font=F(20),fill=K,anchor='mm')
B.paste(im1,(0,70));B.paste(im2,(830,70));g=ImageDraw.Draw(B);g.text((400,38),'Front',font=F(30,1),fill=K,anchor='mm');g.text((1230,38),'Right side',font=F(30,1),fill=K,anchor='mm')
B.save(t.HERE+'/../images/joints.png')
