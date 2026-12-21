"""Development block comparison. New simulator records, one CPU thread."""
from common import np,save,time
from ends_geo_dev import DESIGN,pair,evaluate,shortcut,local,block
import ends_geo_model as model

def run():
    rows=[]
    for i in range(len(DESIGN)):
        t0=time.perf_counter()
        for u in range(4):
            seed=3000200000+i*1000+u*10
            y,r,m,K,c,tau,s=pair(i,seed)
            def add(key,a):
                t=time.perf_counter()
                f=a()
                elapsed=time.perf_counter()-t
                v=evaluate(f,r,s);v['seconds']=elapsed
                rows.append(dict(i=i,m=m,K=K,c=c,u=u,seed=seed,key=key,**v))
            add('layer',lambda:shortcut(y,m,tau))
            add('local',lambda:local(y,m,tau))
            add('cheap',lambda:local(y,m,tau,thermal=1,clock=2,sensor=5))
            pilot=model.chart(y,m,tau)
            geom=model.geometry(pilot,m,tau)
            def prob(**kw):
                a=block.score(pilot,geom,m,tau,**kw)
                return .5*(a[:,0]-a[:,1])
            add('base',lambda:prob())
            add('process',lambda:prob(thermal=2,sensor=0))
            add('sensor',lambda:prob(thermal=1,sensor=5))
            add('joint',lambda:prob(thermal=2,sensor=3))
            if i<3:
                add('detune',lambda:prob(thermal=2,sensor=3,detune=0))
                add('angle',lambda:block.predict(y,m,tau,phase='direct',thermal=2,sensor=3))
                add('static',lambda:block.predict(y,m,tau,radial='fixed',thermal=2,sensor=3))
                add('physical',lambda:block.predict(y,m,tau,within=False,thermal=2,sensor=3))
        save('ends_geo_grid',rows)
        vals=[x for x in rows if x['i']==i]
        keys=list(dict.fromkeys(q['key']for q in vals))
        val=lambda k,h:np.mean([x[h]for x in vals if x['key']==k])
        print(i,m,K,c,round(time.perf_counter()-t0,1),*[f"{k} {val(k,'gain'):.4f}/{val(k,'beta'):.2f}"for k in keys],flush=True)

if __name__=='__main__':run()
