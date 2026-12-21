"""Fixed-seed exploratory decomposition of the implicit likelihood."""
from common import np,save,time
from ends_geo_dev import DESIGN,pair,evaluate,shortcut,local,block
import ends_geo_model as model
import ends_geo_linear as implicit

MODS={
  'volume':{},
  'base':dict(atten=0.,variance=0.,bridge=0.,linear=0.),
  'linear':dict(atten=0.,variance=0.,bridge=0.),
  'no_bridge':dict(bridge=0.),
  'no_detune':dict(detune=0),
  'no_jac':dict(jacobian=0.),
  'no_atten':dict(atten=0.),
  'no_variance':dict(variance=0.),
  'no_update':dict(refine=0.),
  'clock':dict(clock=4),
  'thermal':dict(thermal=2),
  'measurement':dict(sensor=2),
}
GEOM={
  'averaged':dict(within=False),
  'response':dict(response=False),
  'no_blur':dict(radius_blur=0.),
  'direct':dict(phase='direct'),
  'smooth':dict(radial_gain=.25),
  'static':dict(radial='fixed'),
}
def study(i,u,n=384):
    seed=3001000000+1000*i+10*u
    y,r,m,K,c,tau,s=pair(i,seed,n)
    rows=[]
    def add(key,a):
        t=time.perf_counter();f=a();dt=time.perf_counter()-t
        v=evaluate(f,r,s);v['seconds']=dt
        rows.append(dict(i=i,m=m,K=K,c=c,u=u,seed=seed,key=key,**v))
    add('layer',lambda:shortcut(y,m,tau))
    add('local',lambda:local(y,m,tau))
    pilot=model.chart(y,m,tau)
    geom=model.geometry(pilot,m,tau)
    def run(**kw):
        a=implicit.score(pilot,geom,m,tau,**kw)
        return .5*(a[:,0]-a[:,1])
    for key,kw in MODS.items():add(key,lambda:run(**kw))
    for key,kw in GEOM.items():add(key,lambda:implicit.predict(y,m,tau,**kw))
    return rows
def run():
    rows=[]
    for i in range(6):
        start=time.perf_counter()
        for u in range(8 if i<3 else 4):rows.extend(study(i,u))
        save('ends_geo_linear_dev',rows)
        vals=[x for x in rows if x['i']==i];keys=list(dict.fromkeys(q['key']for q in vals))
        val=lambda k,h:np.mean([x[h]for x in vals if x['key']==k])
        print(i,*DESIGN[i],round(time.perf_counter()-start,1),*[f"{k} {val(k,'gain'):.5f}/{val(k,'beta'):.2f}"for k in keys],flush=True)
if __name__=='__main__':run()
