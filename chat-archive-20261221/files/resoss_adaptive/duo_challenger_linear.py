"""Low-dimensional calibration of analytical quadratures with tied source coefficients.

Only measured features enter the design. The sensor-floor and radial-increment
coordinates modulate the radial term, the observed angular increments modulate
the clock term, and both terms respect simultaneous sign reversal.
"""
from common import *
from duo_plan import read_data,AMP,DEV
from duo_challenger_base import pick,groups
import duo_net as joint
from duo_moments import poly,grid
from scipy.optimize import minimize
def features(y,m,detail=1):
    s,h,p=y['s'],y['h'],y['p']
    O,E=y['odd'],y['even']
    n=len(p)
    sr,st,sp=O[:,:2],O[:,2:4],O[:,21:23]
    hr,ht,hp=E[:,:2],E[:,2:4],E[:,36:38]
    sig=np.sqrt(E[:,11:13])
    r0,r1,r=E[:,15:17],E[:,17:19],E[:,19:21]
    def pair(x):
        a=np.asarray(x)
        if a.ndim==0:return np.full((n,2),float(x))
        if a.ndim==1:return np.tile(a[:,None],(1,2))
        return a
    def ln(x):return np.log(np.maximum(1.e-6,x))
    def edge(r):
        v=sig+.02
        first=np.clip((np.sqrt(.45)-r)/v,-5.,5.)
        last=np.clip((r-np.sqrt(1.85))/v,-5.,5.)
        return np.logaddexp(0.,first*1.8)-np.logaddexp(0.,last*1.8)
    p=pair(p)
    angle=st*(1.-p)+sp*p
    hangle=ht*(1.-p)+hp*p
    signal=sr+angle
    info=hr+hangle
    q=signal/np.sqrt(1.+info)
    residual=sr/np.sqrt(.5+hr)
    corr=pair(E[:,9])
    speed=pair(ln(E[:,10]))
    phase=ln(E[:,13:15])
    relative=pair(ln(E[:,25]))
    sigma=ln(sig)
    diff=ln(E[:,23:25])
    radial0=sr/np.sqrt(1.+hr)
    phase0=angle/np.sqrt(1.+hangle)
    # Initial-boundary and damping proxies use circular products that transform
    # as odd features under high-channel sign reversal.
    amp=np.array([[m,1.]])
    rr=np.maximum(.2,r)
    direction=np.array([[-1.,1.]])
    sin0=pair(O[:,10])/np.maximum(.08,(r0[:,0]**m*r0[:,1]))[:,None]
    sin1=pair(O[:,12])/np.maximum(.08,(r1[:,0]**m*r1[:,1]))[:,None]
    b0=direction*amp*edge(r0)*sin0
    b1=direction*amp*edge(r1)*sin1
    damp=direction*amp*O[:,14,None]*(r-.5/rr)
    d0=pair(O[:,10]);d1=pair(O[:,12]);av=pair(O[:,14])
    # Calibration statistic families for linear and quadratic natural terms.
    odd=[sr,st,sp,p*sp,(1.-p)*st,radial0,phase0,q,d0,d1,av,damp,b0,b1]
    even=[hr,ht,hp,p*hp,(1.-p)*ht,ln(1.+info),r,r1-r0,residual**2,q*q]
    both=[sigma,diff,r,ln(1.+info),r1-r0]
    shared=[np.ones(n),p[:,0],E[:,9],E[:,38],E[:,38]*p[:,0],
            E[:,38]/np.sqrt(np.prod(1.+hp,axis=1)),q.prod(1),radial0.prod(1)]
    if detail>=1:
        odd.extend([O[:,15:17],O[:,17:19],O[:,19:21],p*st,p*O[:,19:21]])
        even.extend([sigma,diff,phase,p,E[:,21:23],relative])
        odd.extend([radial0*v for v in both])
        even.extend([(hr/(1.+hr))*v for v in both])
        odd.extend([phase0*v for v in (speed,phase,relative,corr,r)])
        even.extend([(hangle/(1.+hangle))*v for v in (speed,phase,relative,corr,r)])
        shared.extend([E[:,38]*v.mean(1)for v in (sigma,diff,phase,relative)])
    if detail>=2:
        odd.extend([sr*v for v in (sigma,diff,r,r1-r0,phase)])
        even.extend([hr*v for v in (sigma,diff,r,r1-r0,phase)])
        odd.extend([st*v for v in (speed,phase,corr,relative)])
        even.extend([ht*v for v in (speed,phase,corr,relative)])
        odd.extend([sp*v for v in (speed,phase,corr,relative)])
        even.extend([hp*v for v in (speed,phase,corr,relative)])
        odd.extend([sin0,sin1,av*r,av*pair(r.mean(1)),damp*r])
    return [np.stack(z,axis=-1)for z in [odd,even,shared]]
def design(y,m,detail,cfg=None):
    xs=features(y,m,detail)
    if cfg is None:cfg={}
    out=[]
    for j,x in enumerate(xs):
        key='mean'+str(j);width='scale'+str(j)
        if key not in cfg:
            cfg[key]=np.zeros(x.shape[1:]) if j==0 else np.median(x,axis=0)
            cfg[width]=np.maximum(1.e-6,np.percentile(abs(x-cfg[key]),75.,axis=0))
        a=np.clip((x-cfg[key])/cfg[width],-6.,6.)
        if j:a=np.concatenate([np.ones_like(a[...,:1]),a],axis=-1)
        if j==2:out.append(a)
        else:out.extend([a[:,0],a[:,1]])
    return [out[i] for i in (0,1,2,4,3)],cfg
def output(y,cfg):
    f,_=design(y,int(cfg['m']),int(cfg['detail']),cfg)
    return np.column_stack([v@cfg['b'+str(j)]for j,v in enumerate(f)])
def train_input(d,n,detail=1,residual=True,nodes=11):
    y=pick(d['y'],slice(n))
    x,c=design(y,d['m'],detail)
    z,w=grid(nodes)
    P=poly(z)
    b=joint.base(joint.coeff(y),P) if residual else np.zeros((n,len(P)))
    w=b+np.log(w)
    w-=w.max(axis=1,keepdims=True)
    f=[v.astype(float,order='C')for v in x]
    return f,w,P,c
def fit(d,key,n,reg=.03,detail=1,residual=True,nodes=11,inp=None):
    x,w,P,c=inp if inp is not None else train_input(d,n,detail,residual,nodes)
    label=d['label_'+key][:n,:5]
    nt=sum(v.shape[1]for v in x)
    dims=np.cumsum([v.shape[1]for v in x])[:-1]
    def objective(weight):
        beta=np.split(weight,dims)
        m=np.column_stack([a@b for a,b in zip(x,beta)])
        h=m@P.T+w
        mx=h.max(1)
        u=np.exp(h-mx[:,None]);r=u.sum(1)
        loss=(np.log(r)+mx-(m*label).sum(1)).mean()
        diff=((u@P)/r[:,None]-label)/len(r)
        g=np.concatenate([v.T@diff[:,j] for j,v in enumerate(x)])
        return loss+.5*reg*np.dot(weight,weight),g+reg*weight
    sol=minimize(objective,np.zeros(nt),method='L-BFGS-B',jac=True,options=dict(maxiter=85,gtol=3.e-6,ftol=1.e-11))
    b=dict(c)
    b.update(m=int(d['m']),detail=detail,n=n,reg=reg,residual=int(residual),nodes=nodes,key=key,
             nit=int(sol.nit),success=int(sol.success),grad=abs(sol.jac).max(),parameters=nt)
    for j,v in enumerate(np.split(sol.x,dims)):b['b'+str(j)]=v
    return b
def pilot(i=0):
    rows=[]
    for m,u in DEV:
        if i==0 and u>=1:continue
        tr=read_data(m,u,True,True);te=read_data(m,u,False,True)
        y=te['y']
        P=poly(te['theta']/AMP)
        z,w=grid(16);Q=poly(z)
        b=joint.base(joint.coeff(y),Q)+np.log(w)
        norm=joint.logsumexp(b,axis=1)
        cases=([(2048,'local4'),(8192,'hard'),(8192,'rb')] if i==0 else
               [(2048,'local4'),(2048,'local'),(8192,'hard'),(8192,'rb'),(2048,'hard')])
        if i==2:cases=[(2048,'local4'),(8192,'hard'),(8192,'rb')]
        for n,k in cases:
            details=(0,1,2)if i==0 else (1,)
            for detail in details:
                x=train_input(tr,n,detail)
                regs=(.01,.1,.35)if i==0 else ((.015,.05) if i==2 else (.05,))
                for reg in regs:
                    t=time.perf_counter()
                    cfg=fit(tr,k,n,reg,detail,inp=x)
                    sec=time.perf_counter()-t
                    a=output(y,cfg)
                    gap=np.mean((a*P).sum(1)+norm-joint.logsumexp(a@Q.T+b,axis=1))
                    print(m,u,k,n,detail,reg,round(float(gap),5),round(sec,3),cfg['nit'],round(float(cfg['grad']),6),flush=True)
                    rows.append(dict(m=m,u=u,key=k,n=n,detail=detail,reg=reg,gain=gap,nit=cfg['nit'],grad=cfg['grad'],seconds=sec))
            save('duo_challenger_linear'+str(i),rows)
if __name__=='__main__':pilot(*map(int,sys.argv[1:]))
