"""Development only, disjoint from all confirmation records."""
from common import np,save,time
import ends_geo_alias as alias
from ends_geo_dev import DESIGN,pair,evaluate
from ends_geo_quadrature import predict as reference

BASE=dict(motion=0.,slope=0.,transport=0.,shared_extra=0.,joint=False)
CASES={
 'base':BASE,
 'mean':dict(BASE,motion=1.),
 'mean_transport':dict(BASE,motion=1.,transport=1.),
 'mean_jac':dict(BASE,motion=1.,slope=1.),
 'jac':dict(BASE,slope=1.),
 'full':{},
 'no_joint':dict(joint=False),
 'no_atten':dict(atten=0.),
 'no_extra':dict(shared_extra=0.),
}
def check():
    rng=np.random.default_rng(3005000000)
    inv=np.zeros((4,4));T=np.empty((8,12));C=np.empty((3,4,4))
    err=0.
    for j in range(512):
        m=rng.normal(size=(4,4))
        alias._inverse(m.copy(),inv)
        err=max(err,np.max(abs(m@inv-np.eye(4))))
        a=rng.normal(size=(12,12));L=rng.normal(size=(8,12))
        a=a@a.T
        alias._compose(L,a,T,C);b=L@a@L.T
        err=max(err,np.max(abs(C-np.stack([b[:4,:4],b[4:,4:],b[4:,:4]]))))
    assert err<1.e-8
    print('matrix check',err,flush=True)
    rows=[]
    for i in range(18):
        y,r,m,K,c,tau,s=pair(i,3005010000+i,n=8)
        u=reference(y,m,tau,clock=2,prior_order=7)
        z=alias.build(y,m,tau)
        a=alias.score(z,m,tau,clock=2,detune=5,**BASE)
        b=alias.score(z,m,tau,clock=2,detune=5)
        d=alias.predict(y*np.array([1.,-1.]),m,tau,clock=2,detune=5)
        p=alias.model.chart(y,m,tau)
        g=alias.gradient(p,m,tau,step=5.e-6)
        e0=np.max(abs(u-a));e1=np.max(abs(b+d));e2=np.max(abs(g-z[-2]))
        assert max(e0,e1,e2)<1.e-7
        rows.append(dict(i=i,m=m,K=K,c=c,base=e0,antisym=e1,grad=e2))
    save('ends_geo_check_alias',rows)
    print('maximum',*[max(x[k]for x in rows)for k in ('base','antisym','grad')],flush=True)

def run():
    check()
    rows=[]
    for i in range(6):
        start=time.perf_counter()
        for u in range(8 if i<3 else 3):
            seed=3005100000+1000*i+10*u
            y,r,m,K,c,tau,s=pair(i,seed,n=256)
            z=alias.build(y,m,tau)
            base=None
            for k,opt in CASES.items():
                t=time.perf_counter()
                f=alias.score(z,m,tau,clock=2,detune=5,**opt)
                dt=time.perf_counter()-t
                if base is None:base=f
                vals=evaluate(f,r,s)
                vals.update(seconds=dt,rms=np.sqrt(np.mean((f-base)**2)),mad=np.mean(abs(f-base)))
                rows.append(dict(i=i,m=m,K=K,c=c,seed=seed,u=u,key=k,**vals))
        save('ends_geo_alias_dev',rows)
        group=[x for x in rows if x['i']==i]
        val=lambda k,h:np.mean([x[h]for x in group if x['key']==k])
        print(i,*DESIGN[i],round(time.perf_counter()-start,2),
              *[f"{k} {val(k,'gain'):.6f}/{val(k,'rms'):.4f}"for k in CASES],flush=True)
if __name__=='__main__':run()
