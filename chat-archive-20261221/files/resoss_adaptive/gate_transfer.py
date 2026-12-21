"""Fresh held-out designs and involutive alternatives in the two-gain problem."""
from gate_study import *
from orbit_form import alternative
FUTURE={
 'Q':Spec(m=3,K=5,tau=.6,nu=.65,heat=1.25),
 'R':Spec(m=3,K=10,tau=1.08,nu=.8,heat=1.25),
 'S':Spec(m=2,K=10,tau=1.08,nu=.8,heat=1.25),
 'T':Spec(m=3,K=16,tau=.72,nu=.2,heat=.6),
 'U':Spec(m=1,K=8,tau=.96,nu=.5,heat=1.5),
 'V':Spec(m=3,K=8,tau=.96,nu=.5,heat=1.35,gamma=(.18,.1),detune=-.3)}
DESIGN={**{k:SPEC[k]for k in GROUPS},**FUTURE}
DEVICES=list(DESIGN)
FRESH=1024
SETUP=[(k,r)for r in range(20)for k in DEVICES]
def source(k,r):return seed(k,r)if k in GROUPS else 4010000000+1000000*list(FUTURE).index(k)+40000*r
def samplepath(k,r):return ROOT/'gatetrans_data'/f'probe_{k}_{r:02d}.npz'
def cases(k,r):
    path=samplepath(k,r)
    if path.exists():return
    d=DESIGN[k];s=source(k,r)
    start=time.perf_counter()
    a=holdout(d,s,HOLD if k in GROUPS else FRESH)
    z,t,Y=a['z'],a['t'],a['end'][:,0]
    u,j,h=alternative(t,s)
    assert np.max(abs(alternative(u,s)[0]-t))<1.e-10
    q=dict(seed=s,component=j.astype('int8'),spacing=h)
    if k in GROUPS:
        b=load(testpath(k,r))
        assert int(b['seed'])==s and abs(Y-b['Y']).max()<1.e-9
        small=np.arange(0,len(z),max(1,len(z)//5))
        w=forecast(z[small],t[small],d,Y[small],twice=False)
        err=max(abs(w[key]-b['b'][key][small]).max()for key in w)
        assert err<1.e-8,(k,r,err)
        q['error']=err
    else:
        q.update(Y=Y,peak=a['peak'][:,0],b=forecast(z,t,d,Y,twice=False))
    q['alt']=forecast(z,u,d,Y,twice=False)
    q['elapsed']=time.perf_counter()-start
    for field in ('alt','b'):
        for v in q.get(field,{}).values():assert np.isfinite(v).all()
    dump(path,q)
def datasets(k,r):
    p=load(samplepath(k,r))
    if k in GROUPS:q=load(testpath(k,r))
    else:q=p
    assert int(p['seed'])==int(q['seed'])==source(k,r)
    a=q['b'];b=p['alt']
    j,h=p['component'],p['spacing']
    assert len(a['X'])==len(b['X'])==len(j)==len(h)==len(q['Y'])
    idx=np.arange(len(j))
    t=a['X'][:,16:18];u=b['X'][:,16:18]
    assert abs(a['X'][:,12:16]-b['X'][:,12:16]).max()<1.e-10
    assert np.max(abs(abs(t[idx,j]-u[idx,j])-h))<1.e-10
    assert abs(t[idx,1-j]-u[idx,1-j]).max()<1.e-10
    return a,b,q['Y'],j,h
def metrics(a,b):
    logp=-np.logaddexp(0.,b-a)
    err=expit(b-a)
    acc=np.where(a==b,.5,(a>b).astype(float))
    return dict(logp=logp,accuracy=acc,neg_brier=-err**2)
def generate_all(worker,total,start=0,last=260):
    t=time.perf_counter()
    for i,(k,r)in enumerate(SETUP):
        if i%total!=worker or not start<=i<last:continue
        cases(k,r)
        print(i,k,r,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':generate_all(*map(int,sys.argv[1:]))
