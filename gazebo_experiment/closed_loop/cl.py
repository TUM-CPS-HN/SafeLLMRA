import rclpy, sys, math, time, json, numpy as np
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
MODE, SCEN, SEED0, NTR, WALL, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
AUG = (len(sys.argv) > 7 and sys.argv[7] == 'aug6')
import os
TRACE=os.environ.get('TRACE'); OBST=os.environ.get('OBST','yield')
DT=0.1; NP=3; NB=3; H=NP+NB; R_OBS=0.15; R_ROB=0.105; R_C=R_OBS+R_ROB+0.03; D_ACT=2.0; TMAX=25.0; GOAL_D=3.0
# ---------------- data-driven body-frame model from the Gazebo excitation data
def fit():
    a=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','ex_train.npy')); x,y,yaw,v,w,uv,uw=a[:,1],a[:,2],a[:,3],a[:,4],a[:,5],a[:,6],a[:,7]
    def rel(k,r):
        dx=x[k]-x[r]; dy=y[k]-y[r]; c=np.cos(yaw[r]); s=np.sin(yaw[r]); d=yaw[k]-yaw[r]
        return [c*dx+s*dy,-s*dx+c*dy,np.cos(d),np.sin(d)]
    X0=[];X1=[];U=[]
    for k in range(7,len(x)-1):
        for s_ in range(8):
            r=k-s_; p=rel(k,r); q=rel(k+1,r)
            if AUG: p=p+[v[k],w[k]]; q=q+[v[k+1],w[k+1]]
            X0.append(p);X1.append(q);U.append([uv[k],uw[k]])
    X0=np.array(X0);X1=np.array(X1);U=np.array(U); Phi=np.c_[np.ones(len(X0)),X0,U]
    Th,*_=np.linalg.lstsq(Phi,X1,rcond=None); n=X0.shape[1]
    Wb=np.abs(X1-Phi@Th).max(0)*1.1
    return Th[0],Th[1:1+n].T,Th[1+n:].T,Wb,n
C0,A,B,WB,N=fit()
GX0=np.array([0.01,0.01,0.005,0.005]+([0.01,0.01] if AUG else []))
def reach(plan, x0):
    c=x0.copy(); G=np.diag(GX0); cs=[]; hw=[]
    for j in range(H):
        c=C0+A@c+B@plan[j]; G=np.c_[A@G,np.diag(WB)]
        cs.append(c[:2].copy()); hw.append(np.abs(G[:2]).sum(1))
    return np.array(cs),np.array(hw)
def gaps(plan,x0,obs):
    cs,hw=reach(plan,x0); out=[]
    for (o,vo,dyn,young) in obs:
        for j in range(H):
            oj=o+(j+1)*DT*vo
            rho=R_C+((j+2)*DT*0.5 if young else ((j+2)*DT*0.15*math.sqrt(2) if dyn else 0.0))
            d=np.maximum(np.abs(oj-cs[j])-hw[j],0.0)
            out.append(math.hypot(d[0],d[1])-rho)
    return np.array(out) if out else np.array([1.0])
def loss(g): return float((np.maximum(0.03-g,0.0)**2).sum())
def clipu(p):
    p=p.copy(); p[:,0]=np.clip(p[:,0],0,0.5); p[:,1]=np.clip(p[:,1],-0.5,0.5); return p
def adjust(plan,x0,obs):
    ext=np.vstack([clipu(plan),np.zeros((NB,2))]); g=gaps(ext,x0,obs)
    if g.min()>0: return ext,'ok'
    for it in range(8):
        base=loss(g); grad=np.zeros((NP,2))
        for i in range(NP):
            for c in range(2):
                e=ext.copy(); e[i,c]+=1e-3; grad[i,c]=(loss(gaps(e,x0,obs))-base)/1e-3
        nrm=np.linalg.norm(grad)
        if nrm<1e-9: break
        ext[:NP]=clipu(ext[:NP]-0.12*grad/nrm); g=gaps(ext,x0,obs)
        if g.min()>0: return ext,'adjusted'
    return None,'fail'
# ---------------- sensing: ray-cast LiDAR on the (virtual) cylinders, clustering, circle fit, tracking
ANG=np.linspace(-math.pi,math.pi,360,endpoint=False)
def lidar(px,py,centers,rng):
    pts=[]
    if len(centers)==0: return np.zeros((0,2))
    d=np.c_[np.cos(ANG),np.sin(ANG)]; best=np.full(360,np.inf)
    for c in centers:
        oc=np.array([px,py])-c; b=d@oc; cc=oc@oc-R_OBS**2; disc=b*b-cc; ok=disc>=0
        t=np.where(ok,-b-np.sqrt(np.where(ok,disc,0)),np.inf); t=np.where(t>0,t,np.inf); best=np.minimum(best,t)
    hit=best<=3.5; r=best[hit]+rng.normal(0,0.01,hit.sum())
    return np.c_[px+r*np.cos(ANG[hit]),py+r*np.sin(ANG[hit])]
def clusters(P):
    if len(P)==0: return []
    cl=[[P[0]]]
    for p in P[1:]:
        if np.linalg.norm(p-cl[-1][-1])<0.06: cl[-1].append(p)
        else: cl.append([p])
    if len(cl)>1 and np.linalg.norm(cl[0][0]-cl[-1][-1])<0.06: cl[0]=cl[-1]+cl[0]; cl.pop()
    out=[]
    for c in cl:
        c=np.array(c)
        if len(c)<3: continue
        # a single cylinder cannot produce a chord longer than its diameter: split if it does
        if np.linalg.norm(c[0]-c[-1])>2*R_OBS+0.04:
            k=int(np.argmax(np.linalg.norm(np.diff(c,axis=0),axis=1)))+1
            for part in (c[:k],c[k:]):
                if len(part)>=3: out.append(part)
        else: out.append(c)
    return out
def fit_circle(Pc,robot):
    m=Pc.mean(0); u=(m-robot)/max(np.linalg.norm(m-robot),1e-6); c=m+R_OBS*u
    for _ in range(6):
        v=Pc-c; dist=np.linalg.norm(v,axis=1); J=-(v/dist[:,None]); r=dist-R_OBS
        c=c-np.linalg.lstsq(J,r,rcond=None)[0]
    return c
class CL(Node):
    def __init__(self):
        super().__init__('cl',parameter_overrides=[Parameter('use_sim_time',Parameter.Type.BOOL,True)])
        self.pub=self.create_publisher(Twist,'/cmd_vel',10); self.create_subscription(Odometry,'/odom',self.cb,50)
        self.next_t=None; self.trial=-1; self.phase='rest'; self.rest=10; self.results=[]; self.done=False
    def new_trial(self,t,x,y,yaw):
        self.trial+=1
        if self.trial>=NTR: self.done=True; return
        rng=np.random.default_rng(SEED0+self.trial); self.rng=rng
        c,s=math.cos(yaw),math.sin(yaw); Rm=np.array([[c,-s],[s,c]]); p0=np.array([x,y])
        self.goal=p0+Rm@np.array([GOAL_D,0.0])
        cen=[np.array([rng.uniform(0.9,1.3),rng.uniform(-0.25,0.25)])]
        for _ in range(2 if SCEN=='static' else 1):
            for _try in range(200):
                q=np.array([rng.uniform(0.8,2.5),rng.uniform(-0.9,0.9)])
                if all(np.linalg.norm(q-z)>=1.3 for z in cen): cen.append(q); break
        self.static=[p0+Rm@z for z in cen]
        self.dyn=None
        if SCEN=='dynamic':
            side=rng.choice([-1,1]); st=np.array([rng.uniform(1.3,2.1),side*rng.uniform(1.0,1.4)]); vel=np.array([rng.uniform(-0.08,0.08),-side*rng.uniform(0.15,0.35)])
            self.dyn=(p0+Rm@st,Rm@vel)
        self.t0=t; self.dynreset=True; self.stuck=0; self.escape=0; self.tracks=[]; self.backup=np.zeros((H,2)); self.stat=dict(seed=SEED0+self.trial,collision=False,goal=False,cycles=0,adj=0,fb=0,minclear=9.9,path=0.0,ct=[]); self.last=p0.copy(); self.phase='run'
    def end(self):
        s=self.stat; s['time']=round(self.tsim-self.t0,1); s['ct_mean_ms']=round(1e3*float(np.mean(s['ct'])),2) if s['ct'] else 0; s['ct_max_ms']=round(1e3*float(np.max(s['ct'])),2) if s['ct'] else 0; del s['ct']
        self.results.append(s); open(OUT,'a').write(json.dumps(dict(mode=MODE,scen=SCEN,obst=OBST,model='aug6' if AUG else 'pose4',**s))+'\n'); self.phase='rest'; self.rest=10
    def cb(self,m):
        t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9; self.tsim=t
        if self.next_t is None: self.next_t=math.ceil(t*10)/10+0.3
        if t<self.next_t-1e-6 or self.done: return
        self.next_t+=DT
        p=m.pose.pose; q=p.orientation; yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)); x,y=p.position.x,p.position.y
        vm,wm=m.twist.twist.linear.x,m.twist.twist.angular.z
        tw=Twist()
        if self.phase=='rest':
            self.rest-=1; self.pub.publish(tw)
            if self.rest<=0: self.new_trial(t,x,y,yaw)
            return
        s=self.stat; pos=np.array([x,y]); s['path']+=float(np.linalg.norm(pos-self.last)); self.last=pos
        if self.dyn is not None:
            if not hasattr(self,'dynpos') or self.dynreset: self.dynpos=self.dyn[0].copy(); self.dynreset=False
            else:
                gap=np.linalg.norm(pos-self.dynpos)-R_OBS-R_ROB
                if not (OBST=='yield' and abs(vm)<0.02 and gap<0.06): self.dynpos=self.dynpos+DT*self.dyn[1]
        cen=list(self.static)+([self.dynpos] if self.dyn is not None else [])
        clear=min(np.linalg.norm(pos-c)-R_OBS-R_ROB for c in cen); s['minclear']=min(s['minclear'],float(clear))
        if clear<0: s['collision']=True; s['v_at_contact']=round(float(abs(vm)),3); s['robot_stationary']=bool(abs(vm)<0.02); self.pub.publish(tw); self.end(); return
        if np.linalg.norm(pos-self.goal)<0.2: s['goal']=True; self.pub.publish(tw); self.end(); return
        if t-self.t0>TMAX: self.pub.publish(tw); self.end(); return
        tc=time.perf_counter()
        # sensing (both modes): ray-cast LiDAR, clustering, circle fit, tracking
        P=lidar(x,y,cen,self.rng); newt=[]
        for Pc in clusters(P):
            c=fit_circle(Pc,pos); best=None
            for tr in self.tracks:
                dd=np.linalg.norm(tr['c']-c)
                if dd<0.5 and (best is None or dd<best[0]): best=(dd,tr)
            if best is None: newt.append(dict(c=c,v=np.zeros(2),age=0))
            else:
                tr=best[1]; vnew=(c-tr['c'])/DT; newt.append(dict(c=c,v=0.6*tr['v']+0.4*vnew,age=tr['age']+1))
        self.tracks=newt
        # surrogate planner: obstacle-aware potential field, no safety guarantee of its own
        gdir=(self.goal-pos)/max(np.linalg.norm(self.goal-pos),1e-6); des=gdir.copy()
        for tr in self.tracks:
            dv=pos-tr['c']; dc=np.linalg.norm(dv); ds=max(dc-R_OBS-R_ROB,0.03)
            if ds<0.4:
                k=min(0.25*(1.0/ds-1.0/0.4),1.5); n_=dv/dc; tng=np.array([-n_[1],n_[0]])
                if tng@gdir<0: tng=-tng
                des+=k*n_+0.6*k*tng
        self.stuck=self.stuck+1 if abs(vm)<0.02 else 0
        if self.stuck>=8 and self.escape<=0 and self.tracks: self.escape=25
        if self.escape>0 and self.tracks:
            self.escape-=1
            tr=min(self.tracks,key=lambda q: np.linalg.norm(q['c']-pos)); n_=(pos-tr['c'])/np.linalg.norm(pos-tr['c']); tng=np.array([-n_[1],n_[0]])
            if tng@gdir<0: tng=-tng
            des=tng+0.5*n_
        e=math.atan2(des[1],des[0])-yaw; e=math.atan2(math.sin(e),math.cos(e))
        plan=np.tile([0.4*max(0.0,math.cos(e)),float(np.clip(1.5*e,-0.5,0.5))],(NP,1))
        s['cycles']+=1
        if MODE=='unfiltered':
            u=plan[0]
        else:
            cy,sy=math.cos(yaw),math.sin(yaw); RT=np.array([[cy,sy],[-sy,cy]]); obs=[]
            for tr in self.tracks:
                rel=RT@(tr['c']-pos)
                if np.linalg.norm(rel)-R_C>D_ACT: continue
                young=tr['age']<3; dyn=(np.linalg.norm(tr['v'])>0.05) and not young
                obs.append((rel,RT@tr['v'] if dyn else np.zeros(2),dyn,young))
            x0=np.array([0,0,1,0.]+([vm,wm] if AUG else []))
            ext,st=adjust(plan,x0,obs)
            if ext is not None:
                self.backup=ext
                if st=='adjusted': s['adj']+=1
            else: s['fb']+=1
            u=self.backup[0].copy(); self.backup=np.vstack([self.backup[1:],np.zeros((1,2))])
            s['ct'].append(time.perf_counter()-tc)
        if TRACE:
            di=[float(np.linalg.norm(pos-c)-R_OBS-R_ROB) for c in cen]
            open(TRACE,'a').write(json.dumps(dict(t=round(t-self.t0,2),x=round(x,3),y=round(y,3),vm=round(vm,3),wm=round(wm,3),u=[round(float(u[0]),3),round(float(u[1]),3)],clr=[round(d,3) for d in di],ntr=len(self.tracks),trv=[round(float(np.linalg.norm(tr['v'])),2) for tr in self.tracks],age=[tr['age'] for tr in self.tracks],fb=s['fb'],adj=s['adj']))+'\n')
        tw.linear.x=float(u[0]); tw.angular.z=float(u[1]); self.pub.publish(tw)
rclpy.init(); n=CL(); T0=time.time()
while rclpy.ok() and not n.done and time.time()-T0<WALL: rclpy.spin_once(n,timeout_sec=0.05)
n.pub.publish(Twist())
r=n.results; print(MODE,SCEN,'trials',len(r),'collisions',sum(z['collision'] for z in r),'goals',sum(z['goal'] for z in r),'wall',round(time.time()-T0))
for z in r: print(' ',json.dumps(z))
