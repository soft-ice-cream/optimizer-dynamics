"""Sensitivity of finite-q integration to quadrature choice, without targets."""
from rotorx_path import *
from rotorx_prior_data import active_rows,get
def trial(kind):
    rng=np.random.default_rng(2300843301)
    m=4;d,fold=active_rows('rotor',m)
    idx=rng.choice(len(fold),128,replace=False)
    z=get('rotor',m)
    h=d['hist'][idx];r=d['ref'][idx,-1]
    q=.00032 if kind=='brown'else .002
    linear=bound(z['base'][idx,-1]+q*combine(z,kind,m)[idx,-1])
    theta=dict(linear=linear,static=z['base'][idx,-1])
    mass={};rows=[]
    for k in (16,32,64,128,256,512,1024,0):
        for j in range(2 if k else 1):
            seed=2300840000+j
            start=time.perf_counter()
            p=finite(h,r,m,8,q,fold=fold[idx],kind=kind,half=k,seed=seed,N=4096,tolerance=1.e-6)
            name=f'{k}_{j}';theta[name]=p['mean']
            mass[name]=p
            print(name,round(time.perf_counter()-start,1),'diversity',np.round(np.quantile(p['diversity'],[0.,.1,.5]),4),
                   'max',round(p['peak'].max(),5),flush=True)
    mean=.5*(theta['1024_0']+theta['1024_1'])
    for key,pred in theta.items():
        a=abs(mean-pred)
        rec=dict(method=key,rms=np.sqrt(np.mean(a*a)),p50=np.median(a),p90=np.quantile(a,.9),p99=np.quantile(a,.99),
                 high=a.max(),over01=np.sum(a>.01),over05=np.sum(a>.05),effective=0.,peak=0.)
        if key in mass:
            rec.update(effective=mass[key]['diversity'].mean(),peak=mass[key]['peak'].max())
        rows.append(rec)
    write(f'path_precision_{kind}',rows)
    archive(CACHE/f'path_precision_{kind}.npz',dict(rows=idx,**theta,
            diversity=mass['1024_0']['diversity'],peak=mass['1024_0']['peak']))
if __name__=='__main__':trial(sys.argv[1])
