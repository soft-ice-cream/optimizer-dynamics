"""Nuisance quadrature development; these seeds never enter the final test."""
from common import np,save,time
from ends_geo_dev import DESIGN,pair,evaluate,shortcut,local
from ends_geo_linear import predict as baseline
import ends_geo_model as model
import ends_geo_quadrature as quad

RULES={
    'Q':{},
    'prior':dict(prior_order=7),
    'heat':dict(prior_order=7,thermal=1),
    'power':dict(power=-1.),
    'radial':dict(tangent=0.),
    'full':dict(tangent=1.),
    'cold':dict(power=-2.,prior_order=7,heat_power=-.5),
    'nochange':dict(shift=0.),
    'sensor':dict(thermal=1,sensor=2,prior_order=7),
    'two':dict(thermal=2,sensor=2,prior_order=7),
}
def study(i,u,n=256,methods=RULES):
    seed=3002000000+1000*i+10*u
    y,r,m,K,c,tau,s=pair(i,seed,n)
    rows=[]
    def add(key,a):
        t=time.perf_counter();f=a();dt=time.perf_counter()-t
        v=evaluate(f,r,s);v['seconds']=dt
        rows.append(dict(i=i,m=m,K=K,c=c,u=u,seed=seed,key=key,n=n,**v))
    add('layer',lambda:shortcut(y,m,tau))
    add('local',lambda:local(y,m,tau))
    add('plug',lambda:baseline(y,m,tau,thermal=2))
    pilot=model.chart(y,m,tau)
    geom=model.geometry(pilot,m,tau)
    def run(**kw):
        slot=quad.candidates(pilot,m,tau,**kw)
        a=quad.score(pilot,geom,slot,m,tau)
        return .5*(a[:,0]-a[:,1])
    for key,kw in methods.items():add(key,lambda:run(**kw))
    return rows
def run():
    rows=[]
    for i in [0,1,2,3,4,5,6,9,12,15]:
        start=time.perf_counter()
        for u in range(6 if i<6 else 3):rows.extend(study(i,u))
        save('ends_geo_quad_dev',rows)
        vals=[x for x in rows if x['i']==i];keys=list(dict.fromkeys(q['key']for q in vals))
        val=lambda k,h:np.mean([x[h]for x in vals if x['key']==k])
        print(i,*DESIGN[i],round(time.perf_counter()-start,1),*[f"{k} {val(k,'gain'):.5f}/{val(k,'beta'):.2f}"for k in keys],flush=True)
if __name__=='__main__':run()
