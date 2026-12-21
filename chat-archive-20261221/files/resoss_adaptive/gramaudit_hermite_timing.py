"""Single-thread time of isolated posterior/fit methods using fresh records."""
from common import np,save,time
from scipy.linalg import cho_solve,cho_factor
from gramaudit_hermite_fit import PRIORS,DENSE
from gramaudit_hermite import first_pair,beta_moments
from gramaudit_hermite_fast import hermite4,standard
from gramaudit_orbit import four
from gramaudit_orbit_beta import normalized,beta_chart
from gramaudit_beta_fit import gram
from gramaudit_beta_data import physical,rule,working,student
from gramaudit_sigma_check import statics
from gramaudit_sigma_fit import init
from period_core import draws
from gram_sensor import gaussian
from slowpair import mix,proxy,AMP
from slowpair_netgrid import digital


BASE=3180991000
CASES=tuple((a,c,K,3,la)for a,c in PRIORS for K in (12,48)for la in (1.,8.64))
N=256
TRIALS=8
LABELS=('H4','binary','four','array','dense')
STAMP=time.perf_counter_ns


def fit(case,method,seed,n=N):
    t0=STAMP()
    a,c,K,m,la=case
    b=la/np.sqrt(K)
    mu,M=beta_moments(a,c,5)
    d=draws(n,K,m,seed)
    W=init(seed+2)
    anchor=2.*np.random.default_rng(seed+1).beta(a,c,n)-1.
    t1=STAMP()
    if method in ('four','array') and not a==c:
        t,p,x,w=beta_chart(anchor,a,c)
    else:
        t,p=first_pair(anchor,a,c)
        if method in ('four','array'):
            x,w=four(anchor)
        if method=='dense':
            nodes,weights=rule(a,c,DENSE)
            x=np.broadcast_to(nodes,(n,DENSE))
            w=np.broadcast_to(weights,(n,DENSE))
        if method=='binary':
            x,w=t,p
    t2=STAMP()
    y=physical(d,t,m,la)
    flat=y.reshape(2*n,K,2)
    prior=working(flat,m,la,a,c).reshape(n,2)
    feat=student(flat,m,la,W)[0].reshape(n,2,-1)
    raw=np.sum(feat*((prior-t)*p/b)[:,:,None],axis=1)
    z=gaussian(d,m,la)[2]
    x0,latent=statics(d)
    px=np.stack([proxy(x0,z,u,m,la)[0]for u in t.T],axis=1)
    f=student(px.reshape(2*n,K,2),m,la,W)[0].reshape(n,2,-1)
    obs,sp,trend,_,rad,R=mix.frame(z,m,la/K,x=x0)
    grid=digital(latent[:,:2],d[5],latent[:,3],6)
    e=mix.evidence(obs,sp,trend,R,rad,d[6]**2,grid)
    t3=STAMP()
    if method=='H4':
        vals=hermite4(e,t,p,mu,M,b,AMP)
    elif method in ('array','dense'):
        vals=normalized(e,t,x,w,b*AMP,mu)/b
    else:
        vals=standard(e,t,x,w,mu,b,AMP)
    t4=STAMP()
    D=raw-np.sum(f*((vals-(t-mu)/b)*p)[:,:,None],axis=1)
    B=gram(feat,p)
    ridge=max(.1*np.trace(B)/len(B),1.e-12)
    v=-cho_solve(cho_factor(1.1*B+ridge*np.eye(len(B))),D.mean(0))
    t5=STAMP()
    assert np.isfinite(v).all()
    ms=lambda u:1.e-6*u
    return v,dict(chart=ms(t2-t1),label=ms(t4-t3),increment=ms(t2-t1+t4-t3),total=ms(t5-t0))


def run():
    for method in LABELS:
        fit(CASES[0],method,BASE+8000,64)
        fit(CASES[8],method,BASE+8010,64)
    raw=[]
    rows=[]
    tic=time.perf_counter()
    for i,case in enumerate(CASES):
        a,c,K,m,la=case
        for j in range(TRIALS):
            seed=BASE+i*550+j*60
            methods=np.roll(LABELS,(i+j)%len(LABELS))
            if j>=TRIALS//2:methods=methods[::-1]
            sol={}
            for method in methods:
                sol[method],timing=fit(case,method,seed)
                raw.append(dict(i=i,a=a,c=c,K=K,m=m,la=la,n=N,rep=j,seed=seed,
                                method=method,**timing))
            delta=np.max(abs(sol['four']-sol['array']))/(1.+np.max(abs(sol['four'])))
            assert delta<1.e-9,delta
        for method in LABELS:
            z=[r for r in raw if r['method']==method and r['i']==i]
            row=dict(i=i,a=a,c=c,K=K,m=m,la=la,n=N,reps=TRIALS,method=method)
            for col in ('label','chart','increment','total'):
                lo,median,hi=np.quantile([r[col]for r in z],[.25,.5,.75])
                row[col]=median
                row[col+'_q25']=lo
                row[col+'_q75']=hi
            rows.append(row)
        save('gramaudit_hermite_timing_raw',raw)
        save('gramaudit_hermite_timing',rows)
        print(i,round(time.perf_counter()-tic,1),flush=True)


if __name__=='__main__':run()
