"""Independent development data for endpoint information bounds."""
from common import np,time,save
from period_core import draws
from ends_geo_dev import DESIGN,local
from ends_geo_study import predict
from ends_geo_bound import bank,posterior,scores,reward,gain

CONFIGS={
    'frozen':dict(guide='flat'),
    'free':dict(guide='nonlinear'),
    'dual':dict(guide='dual'),
    'center':dict(guide='center'),
    'stat':dict(guide='center',pool=16),
    'stat_free':dict(guide='nonlinear',pool=16),
    'no_transport':dict(guide='nonlinear',mode='none',strength=0.),
}
def measure(b,f,k):
    v=scores(b,f,k)
    mean,pi=posterior(b,k)
    M=b['M']
    v.update(second=M*(mean-b['raw'])*mean,change=M*(mean-b['raw'])*f,
             label=M*mean,mass=M,initial=M*gain(b['raw']),delta=M*(mean-b['raw'])**2,
             hard=M*reward(f,b['anchor_sign']))
    for j in (0.,2.,32.):v[f'omit{int(j)}']=scores(b,f,k,shrink=j)['loo']
    return {k:float(np.mean(x))for k,x in v.items()}

def run():
    rows=[]
    for i in (0,1,2,3,6,9,12,15):
        m,K,c=DESIGN[i];tau=c/K
        start=time.perf_counter()
        n=128;count=32 if K<48 else 16
        for u in range(6 if i<4 else 4):
            seed=3007600000+10000*i+100*u
            d=draws(n,K,m,seed)
            f=None
            for key,opt in CONFIGS.items():
                if K==48 and key in ('dual','center'):continue
                t=time.perf_counter()
                b=bank(d,m,tau,seed+1,count=count,**opt)
                elapsed=time.perf_counter()-t
                if f is None or key=='no_transport':
                    f=predict('implicit' if i<3 else 'local',b['y'],m,tau)
                    y=b['y']
                elif not np.array_equal(b['y'],y):raise ArithmeticError('Bad comparison pairing.')
                for k in (1,4,8,count):
                    vals=measure(b,f,k)
                    rows.append(dict(i=i,m=m,K=K,c=c,u=u,n=n,k=k,seed=seed,key=key,
                                 elapsed=elapsed,error=b['bridge_error'],**vals))
        save('ends_geo_bound_dev',rows)
        def val(key,k):
            return np.mean([z[k]for z in rows if (z['i'],z['key'],z['k'])==(i,key,count)])
        keys=[k for k in CONFIGS if any(z['i']==i and z['key']==k for z in rows)]
        print(i,m,K,c,round(time.perf_counter()-start,1),
              *[f"{key} {val(key,'gap'):.5g}/{val(key,'stay'):.2f}"for key in keys],flush=True)
if __name__=='__main__':run()
