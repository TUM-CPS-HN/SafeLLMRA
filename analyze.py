import numpy as np, json
from scipy.optimize import linprog
from scipy.spatial import cKDTree
rng=np.random.default_rng(0)
H=8; DT=0.1
def load(f):
    a=np.load(f); return dict(t=a[:,0],x=a[:,1],y=a[:,2],yaw=a[:,3],v=a[:,4],w=a[:,5],uv=a[:,6],uw=a[:,7])
tr=load('ex_train.npy'); te=load('ex_test2.npy')
def rel(d,k,r):   # pose k relative to pose r -> [px,py,cos,sin]
    dx=d['x'][k]-d['x'][r]; dy=d['y'][k]-d['y'][r]; c=np.cos(d['yaw'][r]); s=np.sin(d['yaw'][r]); dpsi=d['yaw'][k]-d['yaw'][r]
    return np.array([c*dx+s*dy, -s*dx+c*dy, np.cos(dpsi), np.sin(dpsi)])
def build(d, aug):
    X0=[];X1=[];U=[]
    N=len(d['t'])-1
    for k in range(H,N):
        for s in range(0,H):
            r=k-s
            a=rel(d,k,r); b=rel(d,k+1,r)
            if aug: a=np.r_[a,d['v'][k],d['w'][k]]; b=np.r_[b,d['v'][k+1],d['w'][k+1]]
            X0.append(a);X1.append(b);U.append([d['uv'][k],d['uw'][k]])
    return np.array(X0),np.array(X1),np.array(U)
out={}
# ---- input coverage of the training data over the admissible input set
Uin=np.c_[tr['uv'],tr['uw']]
g=np.stack(np.meshgrid(np.linspace(0,0.5,201),np.linspace(-0.5,0.5,401)),-1).reshape(-1,2)
dmin,_=cKDTree(Uin).query(g)
out['inputs']=dict(v_range=[float(Uin[:,0].min()),float(Uin[:,0].max())],w_range=[float(Uin[:,1].min()),float(Uin[:,1].max())],distinct=int(len(np.unique(Uin.round(6),axis=0))),delta_inputs=float(dmin.max()))
for aug in (False,True):
    tag='aug6' if aug else 'pose4'
    X0,X1,U=build(tr,aug); n=X0.shape[1]
    Phi=np.c_[np.ones(len(X0)),X0,U]
    Th,*_=np.linalg.lstsq(Phi,X1,rcond=None)          # x+ = Th^T [1;x;u]
    R=X1-Phi@Th; box=np.abs(R).max(0)
    Xt0,Xt1,Ut=build(te,aug); Rt=Xt1-np.c_[np.ones(len(Xt0)),Xt0,Ut]@Th
    # covering radius of training points in z=[x;u] over the region spanned by the data (sampling estimate)
    Z=np.c_[X0,U]; lo,hi=Z.min(0),Z.max(0); S=rng.uniform(lo,hi,size=(100000,Z.shape[1])); dz,_=cKDTree(Z).query(S)
    # Lipschitz estimate: largest difference quotient over random pairs with separation >= 0.05
    i=rng.integers(0,len(Z),400000); j=rng.integers(0,len(Z),400000); sep=np.linalg.norm(Z[i]-Z[j],axis=1); m=sep>=0.05
    Lq=np.linalg.norm(X1[i[m]]-X1[j[m]],axis=1)/sep[m]
    Li=[float((np.abs(X1[i[m],c]-X1[j[m],c])/sep[m]).max()) for c in range(n)]
    out[tag]=dict(samples=int(len(X0)),resid_max_train=box.tolist(),resid_std_train=R.std(0).tolist(),
                  heldout_inside_trainbox=(np.abs(Rt)<=box).mean(0).tolist(),resid_max_test=np.abs(Rt).max(0).tolist(),
                  delta_data_region=float(dz.max()),L=float(Lq.max()),Li=Li)
    # ---- multi-step validity on held-out windows: zonotope propagation with W = training residual box
    c0=Th[0]; A=Th[1:1+n].T; B=Th[1+n:].T
    def run(Wbox, gx0, nwin=600):
        viol=np.zeros(H+1,int); hw=np.zeros(H+1); cnt=0
        ks=rng.choice(np.arange(0,len(te['t'])-H-1),nwin,replace=False)
        for k0 in ks:
            x0=np.array([0,0,1,0.]); 
            if aug: x0=np.r_[x0,te['v'][k0],te['w'][k0]]
            c=x0.copy(); G=np.diag(gx0) if gx0 is not None else np.zeros((n,0))
            for j in range(1,H+1):
                u=np.array([te['uv'][k0+j-1],te['uw'][k0+j-1]])
                c=c0+A@c+B@u; G=np.c_[A@G,np.diag(Wbox)]
                true=rel(te,k0+j,k0)
                # exact membership of the true position in the 2-D projection of the zonotope (LP)
                Gp=G[:2]; m_=Gp.shape[1]
                res=linprog(np.r_[np.zeros(m_),1],A_eq=np.c_[Gp,np.zeros((2,1))],b_eq=true[:2]-c[:2],
                            A_ub=np.r_[np.c_[np.eye(m_),-np.ones((m_,1))],np.c_[-np.eye(m_),-np.ones((m_,1))]],b_ub=np.zeros(2*m_),bounds=[(None,None)]*m_+[(0,None)],method='highs')
                if (not res.success) or res.x[-1]>1+1e-7: viol[j]+=1
                hw[j]+=np.abs(Gp).sum(1).max()
            cnt+=1
        return (viol/cnt).tolist(), (hw/cnt).tolist()
    v1,h1=run(box,None); out[tag]['violation_rate_by_depth_W_trainbox']=v1; out[tag]['pos_halfwidth_by_depth']=h1
    v2,h2=run(box*1.25,None); out[tag]['violation_rate_by_depth_W_1.25x']=v2
    v3,h3=run(np.full(n,1e-4),None,nwin=300); out[tag]['violation_rate_by_depth_W_1e-4']=v3
json.dump(out,open('gazebo_analysis.json','w'),indent=1)
for k,v in out.items(): print(k, json.dumps(v)[:900]); print()
