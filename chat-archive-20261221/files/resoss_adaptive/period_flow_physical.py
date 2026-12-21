"""Physical-force fields and safeguards against high-order tilt amplification."""
from period_flow import *
import period_flow_kernel as pf
def local_fields(data,m,t,f,tau=TAU):
    # Return coefficients in the full (q,u) affine coordinates. The
    # innovation xi = u - theta*d(q) is available for matched simulations.
    n,K=f.q.shape[:2]
    h=tau/(K*S)
    g=np.exp(-2*data[3]*h)
    w=np.broadcast_to((-h*g/np.sqrt(data[2]*(1.-g*g)))[:,None,:,None],f.q.shape).copy()
    w[:,0,:,0]*=.5
    x=f.q[:,:,0];y=f.q[:,:,1]
    a=w[:,:,0]*m;b=w[:,:,1]
    power=x**(m-1);p=a*power
    e=a*(m-1)*x**max(0,m-2)*y
    d=np.stack([p*y,b*x*power],axis=2)
    xi=data[7]
    adj=np.stack([xi[:,:,0]*e+xi[:,:,1]*b*m*power,xi[:,:,0]*p],axis=2)
    trace=(e*f.covqu[:,:,0]).sum(axis=(1,2))
    return d,adj,trace
def dot(x,y):return (x*y).sum((1,2,3))
def basic(data,m,t,f,vel,tau=TAU):
    d,adj,trace=local_fields(data,m,t,f,tau)
    xi=data[7]
    raw=dot(d,xi)
    # The normal coordinate is (u,eta), not just u. At the observed
    # realization Pi@(u,eta) has thermal part u-uhat, including the
    # sensor contribution. The tilt itself only depends on q and u.
    proj=pf.covariance(f,(np.zeros_like(d),d),(adj,d))
    thermal=raw-dot(f.u-f.uhat,d)+t*proj+trace
    kappa=clock_stats(data,vel)[0]-f.ell-t*(dot(adj,f.qdot)+dot(d,f.udot))
    return raw,thermal,kappa
def labels(data,m,theta,tau=TAU,extra=False):
    t=np.broadcast_to(theta,(len(data[0]),)).copy().astype(float)
    y=physical(data,m,tau,theta=t)[0]
    v=direction(smooth(data,y,tau),data,m,tau)
    f=pf.fields(data,m,t,v,tau)
    assert np.max(abs(y-f.y))<1.e-8
    raw,heat,clock=basic(data,m,t,f,v,tau)
    out=dict(path=raw,force=heat,force_clock=heat+clock,clock=raw+clock)
    if extra:
        for j,a in enumerate([0.,.5,1.]):
            w,A,B,P,T=components(data,m,t*a,f,tau)
            H,D,H0,D0=w.T[:4]
            d,q,_=local_fields(data,m,t,f,tau)
            adj=t[:,None,None,None]*q
            th=H0-t*(a*D0+(1.-a)*D)+pf.covariance(f,(A,B),(adj,t[:,None,None,None]*d))
            out['tilt'+str(j)]=th+clock
    return y,out
def dev():
    rows=[]
    for m in (1,2,3):
        bag=[]
        for u in range(48):
            seed=1603000000+m*10000+u
            data=draws(256,12,m,seed)
            t=np.tile([0.,.2,.5,.8],64)*np.random.default_rng(seed+500).choice([-1.,1.],size=256)
            y,z=labels(data,m,t,extra=True)
            if u==0:
                import period_flow as orig
                y0,z0=orig.labels(data,m,t)
                for a,b in [('tilt2','flow'),('clock','clock'),('path','path')]:
                    assert np.max(abs(z[a]-z0[b]))<1.e-8
            bag.append(z)
        for j,t in enumerate([0.,.2,.5,.8]):
            info={k:np.concatenate([d[k][j::4]for d in bag]) for k in bag[0]}
            print(m,t,[(k,round(float((a*a).mean()),3))for k,a in info.items()],flush=True)
            for k,a in info.items():
                rows.append(dict(m=m,t=t,key=k,mean=a.mean(),var=a.var(),peak=abs(a).max(),n=len(a)))
        save('period_flow_physical',rows)
if __name__=='__main__':dev()
