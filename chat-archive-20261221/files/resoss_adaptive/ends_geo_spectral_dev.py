"""Development and numerical checks for rank-one detuning integration."""
from common import np,save,time
from ends_geo_dev import DESIGN,pair,evaluate,shortcut,local
import ends_geo_spectral as spec
from ends_geo_quadrature import predict as solve
from scipy.special import logsumexp
from mixture_limit import legendre

RULES={
  'delta':{},
  'radius':dict(radial='smooth'),
  'fully':dict(radial='smooth',carrier=True),
  'small':dict(thermal=1,sensor=5,clock=2),
  'Q1':dict(thermal=2,compress=True,sensor=1,clock=2),
  'Q2':dict(thermal=2,compress=True,sensor=2,clock=2),
  'Q3':dict(thermal=2,compress=True,sensor=3,clock=3),
  'Q4':dict(thermal=2,compress=True,sensor=2,clock=3,prior_order=7),
}
def check():
    z,w=legendre(180,-1.3,1.3)
    err=0.
    for d in np.r_[0.,np.logspace(-10,2,31)]:
        for a in np.r_[0.,np.logspace(-12,2.4,50),-.001,-1.,-10.]:
            estimate=spec._logint(a,d,1.3)
            truth=logsumexp(a*z-.5*d*z*z+np.log(w))
            err=max(err,abs(estimate-truth))
    assert err<1.e-9
    print('maximum rank-one detuning error',err,flush=True)
    rows=[]
    for i in range(18):
        y,r,m,K,c,tau,s=pair(i,3003100000+i,5)
        a=local(y,m,tau)
        null=spec.predict(y,m,tau,cut=0.)
        error=np.max(abs(a-null))
        assert error<1.e-9
        rows.append(dict(i=i,m=m,K=K,c=c,error=error,rank1=err))
    save('ends_geo_check_spectral',rows)
def study(i,u,n=256):
    seed=3002000000+1000*i+10*u
    y,r,m,K,c,tau,s=pair(i,seed,n)
    rows=[]
    def add(key,a):
        t=time.perf_counter();f=a();dt=time.perf_counter()-t
        v=evaluate(f,r,s);v['seconds']=dt
        rows.append(dict(i=i,m=m,K=K,c=c,u=u,seed=seed,key=key,n=n,**v))
    add('layer',lambda:shortcut(y,m,tau))
    add('local',lambda:local(y,m,tau))
    for key,kw in RULES.items():add(key,lambda:spec.predict(y,m,tau,**kw))
    if i<3:
        for order in (5,13):add(f'imp{order}',lambda:solve(y,m,tau,detune=order))
    return rows
def run():
    check()
    rows=[]
    for i in range(18):
        start=time.perf_counter()
        for u in range(8 if i<6 else 4):rows.extend(study(i,u))
        save('ends_geo_spectral_dev',rows)
        vals=[x for x in rows if x['i']==i];keys=list(dict.fromkeys(q['key']for q in vals))
        val=lambda k,h:np.mean([x[h]for x in vals if x['key']==k])
        print(i,*DESIGN[i],round(time.perf_counter()-start,1),*[f"{k} {val(k,'gain'):.5f}"for k in keys],flush=True)
if __name__=='__main__':run()
