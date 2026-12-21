"""Physics simulations for continuous-coupling posterior experiments."""
from posterior_gate import *
from period_store import load,dump
from period_shift import mask,draws,TAU,physical
import period_readout as pr
STORE=ROOT/'posterior_cache'
def proxies(d,m,tau=TAU):
    q,p,th,gamma,det,nu,sig=d[:7]
    shared=mask(d)
    z=(q-1j*p)/np.sqrt(2.)
    w=z[:,1]*z[:,0].conj()**m
    ratio=w/abs(w)
    r2=abs(z)**2
    v=th*gamma
    # Frozen-amplitude variance rate of the slow relative angle.
    factor=np.array([[m*m,1.]])
    var=(v/r2*factor).sum(1)+(nu*nu*factor).sum(1)*(~shared)
    arg=2.*tau*(1j*(det[:,1]-m*det[:,0])-var)
    cos2=.5+.5*(ratio**2*np.expm1(arg)/arg).real
    # Radial second moments of the uncoupled averaged system at mid-window.
    r=np.sqrt(th+(r2-th)*np.exp(-tau*gamma))
    scale=2.**(-.5*(m+1))
    R=scale*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])
    clock=r*nu
    H=(R*R/v).sum(1)
    A=R*clock/v
    B=clock**2/v
    removable=(A**2/(1.+B)).sum(1)
    removable[shared]=(A.sum(1)**2/(1.+B.sum(1)))[shared]
    P=tau*(H-removable*cos2)
    assert np.all(P>0.) and np.all(P<=tau*H+1.e-10)
    return dict(energy=P,heat_energy=tau*H,angle=cos2,shared=shared)
def build(n,m,seed,K=12,amp=AMP,tangent=False,supervise=True):
    bag=[]
    for i in range(0,n,256):
        count=min(256,n-i)
        d=draws(count,K,m,seed+i//256)
        z=np.random.default_rng(seed+1000+i//256).normal(size=count)
        theta,dr=coupling(z,amp)
        rec=dict(z=z,theta=theta,jac=dr,**proxies(d,m))
        if supervise:
            import period_flow_fast as ff
            y,l=ff.labels(d,m,theta)
            if tangent:
                import period_tangent as pt
                for mode in ('all','smooth'):
                    v,ell=pt.generate(d,m,theta,mode=mode)
                    assert np.max(abs(y-v))<1.e-8
                    l['minimum' if mode=='all' else 'tangent']=ell
            rec.update({k:v*dr for k,v in l.items()})
        else:
            y=physical(d,m,theta=theta)[0]
        rec['obs']=y
        bag.append(rec)
    u={k:np.concatenate([t[k]for t in bag])for k in bag[0]}
    u.update(y=pr.features(u.pop('obs'),m),m=m,K=K,amp=amp,seed=seed)
    return u
def devfile(m,k):return STORE/f'dev_{m}_{k}.npz'
def develop():
    for m in (3,2,1):
        start=1621000000+m*1000000
        for k,n in [('hold',6144),(0,2048),(1,2048),(2,2048)]:
            name=devfile(m,k)
            if name.exists()and '--force'not in sys.argv:continue
            seed=start+(100000 if k=='hold'else 10000*k)
            x=build(n,m,seed,tangent=True)
            dump(name,x)
            print(m,k,[(j,round(float((x[j]**2).mean()),3))for j in ('path','force','force_clock','tangent','minimum')],flush=True)
if __name__=='__main__':develop()
