"""Circular moment projection with a common phase diffusion and a slow residual."""
from rotorx_core import *
from rotorx_spectral import predictive
from functools import lru_cache
def variance(u,lag):
    z=(u[:,lag:]*u[:,:-lag].conj()).mean(1)
    return np.clip(-2.*np.log(np.maximum(abs(z),.03)),2.e-5,6.)
def increments(x):
    a=variance(x,1)
    b=variance(x,2)
    return a,np.clip(b/a-1.,.02,.98)
def velocity(z,n=H):
    u=z[:,-n:]
    return np.angle((u[:,1:]*u[:,:-1].conj()).mean(1))
def lift_def(m,mode):
    if mode=='own':return (0,)
    if mode=='link':return (m,)
    if mode=='edges':return (0,m)
    if mode in ('half','split','frozen','reverse'):return (0,m//2,m)
    if mode=='full':return tuple(range(m+1))
    if mode=='wrong':return (0,-(m//2),-m)
    raise KeyError(mode)
DEFAULT=tuple(range(H))
@lru_cache(None)
def grid(indices,orders,m,t,mode=None):
    i=np.tile(indices,len(orders))
    a=np.repeat(orders,len(indices)).astype(float)
    d=m-a
    times=t-i
    if times.min()<1:raise ArithmeticError
    left=times[:,None]
    cc=d[:,None]*d[None,:]
    if mode=='split':cc=m*m+a[:,None]*a[None,:]
    if mode=='reverse':cc=(m+a)[:,None]*(m+a)[None,:]
    speed=left*times
    elapsed=np.minimum(left,times)
    same=(i[:,None]==i[None,:]).astype(float)
    xx=a[:,None]*a[None,:]
    return i,a,d,times,np.stack([cc*elapsed,elapsed,cc*speed,speed,xx*same,same,xx])
def matrices(params,A,reg=2.e-5):
    # G excludes a common target measurement term, which cancels from K.
    n=len(params)
    k=A.shape[-1]
    G=(params@A.reshape(7,-1)).reshape(n,k,k)
    v=G.diagonal(axis1=1,axis2=2)
    r=np.exp(-.5*(v+params[:,5:6]))
    K=np.exp(G-.5*(v[:,None,:]+v[:,:,None]))
    if reg>0:K[:,np.arange(k),np.arange(k)]+=reg
    return K,r
def params(c,q,b,e,sx,sy,tail):
    p=np.stack([c,q,b,e,sx,sy,tail],axis=1)
    if not(np.isfinite(p).all()and np.min(p)>=0.):raise ArithmeticError
    return p
def lifted(x,y,f,wx,wy,p,m,t,mode='half',indices=DEFAULT,reg=2.e-5,details=False):
    i,a,d,u,A=grid(indices,lift_def(m,mode),m,int(t),mode)
    if mode=='frozen':
        p=p.copy()
        p[:,2:4]+=p[:,:2]/(H-1)
        p[:,:2]=0.
    K,r=matrices(p,A,reg=reg)
    sol=np.linalg.solve(K,r[...,None])[...,0]
    value=np.sum(sol*r,1)
    phase=wy[:,None]*u
    base=x[:,i].conj()*f[:,None]*char(-wx[:,None]*u)
    raw=np.where((abs(base)>0)|(a==0),char(np.angle(base)*a),0.)
    obs=y[:,i]*char(phase)*raw
    pred=np.sum(sol*obs,1)
    if not np.isfinite(pred).all():raise ArithmeticError
    return (pred,value,sol,obs)if details else(bound(pred),value)
def families(hist,ref,m,s):
    x,y=unit(hist).transpose(2,0,1)
    f=unit(ref)
    q=y*x.conj()**m
    vx,px=increments(x);vy,py=increments(y);vr,pr=increments(q)
    # Process variances from first and second differences. The truncation
    # is a plug-in regularizer, not an assumption of exact identification.
    upper=np.minimum(vx,vy/m**2)
    cc=np.clip((vy+m*m*vx-vr)/(2*m*m),.02*upper,.98*upper)
    vel=velocity(x);raw=velocity(y)
    mean=velocity(q)
    j=s['ws']
    xw=s['wx'];yw=s['wy']
    qx=np.minimum(vx,vy/m**2).clip(1.e-7)
    def family(name,wx,wd,common,residue,beta=1.,drift=1.):
        # Correct the y-speed using an estimated offset in the slow frame.
        sx=np.maximum(.5*(vx-common),.001*vx)
        sy=np.maximum(.5*(vy-residue-m**2*common),.001*vy)
        bx=beta*(common/(H-1)+12.*sx/(H*(H**2-1)))
        by=drift*(residue/(H-1)+12.*(sy+sx*m*m)/(H*(H**2-1)))
        return name,(wx,m*wx+wd,(common,residue,bx,by,sx,sy))
    z=np.zeros_like(vx)
    out=dict([
        family('locked',s['map_s'],z,.02*qx,.01*vy,.8,.015),
        family('slow',j,z,.45*cc,.05*vy,.8,.05),
        family('flex',xw,angle(yw-m*xw),.5*(.5*qx+cc),
               np.maximum(.025*vy,py*vy-.5*(.5*qx+cc)*m*m),1.,1.),
        family('diffuse',vel,z,.92*qx,np.maximum(.05*vy,.7*vy-.92*m*m*qx),1.,.1),
        family('relative',vel,mean,.5*(.9*qx+cc),
               np.maximum(.025*vy,pr*vr),.8,.6),
        family('free',xw,angle(yw-m*xw),.01*qx,py*vy,1.,1.),
    ])
    return out,dict(vx=vx,vy=vy,vr=vr,px=px,py=py,pr=pr,cc=cc,upper=upper,v=vel,w=raw,wd=mean)
def predict(hist,ref,m,s,arms=('edges','half'),family=None):
    families0,diag=families(hist,ref,m,s)
    x,y=unit(hist).transpose(2,0,1)
    f=unit(ref)
    expected=rms(hist[:,:,0])[:,None]
    # No target or intermediate observations are used. Endpoint amplitude
    # controls uncertainty only for its own query.
    err=np.clip((expected/np.maximum(abs(ref),1.e-20))**2,.25,100.)
    predictions,improve={},{}
    for name,(wx,wy,p)in families0.items():
        if family is not None and name not in family:continue
        cc,cr,bx,by,sx,sy=p
        for j,t in enumerate(T):
            tail=np.minimum(5.,sx*err[:,j])
            P=params(cc,cr,bx,by,sx,sy,tail)
            for mode in arms:
                z,g=lifted(x,y,f[:,j],wx,wy,P,m,t,mode)
                key=mode+'_'+name
                predictions.setdefault(key,[]).append(z)
                improve.setdefault(key,[]).append(g)
    return [{k:np.stack(v,axis=1)for k,v in q.items()}for q in (predictions,improve)]+[diag]
def develop():
    d=data('dev2',True)
    hf=d['hist'];ref=d['ref']
    out=[];t=time.perf_counter()
    for j in parts(len(hf),192):
        spec=predictive(hf[j],ref[j],2,N=512)
        a=predict(hf[j],ref[j],2,spec,arms=('edges','half','own','link'))[0]
        out.append(a)
    print('elapsed',time.perf_counter()-t,flush=True)
    pred=mixed(out)
    rows=[dict(method=k,dev=risk(d,v))for k,v in pred.items()]
    write('dev_moment',rows)
    for line in rows:print(line,flush=True)
if __name__=='__main__':develop()
