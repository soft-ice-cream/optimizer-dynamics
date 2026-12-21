"""Convergence diagnostics on preselected histories only, without response labels."""
from rotorx_path_adapt import *
from rotorx_prior_data import active_rows
def trial(kind):
    m=4;d,fold=active_rows('rotor',m)
    p0=load(CACHE/f'path_precision_{kind}.npz')
    idx=p0['rows']
    h=d['hist'][idx];r=d['ref'][idx,-1]
    q=.00032 if kind=='brown'else .002
    out={};rows=[]
    for half in (16,32,64,128,256,512,1024,0):
        for j in range(2 if half else 1):
            start=time.perf_counter()
            key=f'{half}_{j}'
            z=adapted(h,r,m,8,q,fold=fold[idx],kind=kind,half=half,seed=2300840000+j)
            out[key]=z['mean']
            if half==32 and not j:
                write(f'laplace_details_{kind}',[dict(j=k,**{a:v[i]for a,v in z.items()if a!='mean'})for i,k in enumerate(idx)])
            rows.append(dict(half=half,seed=j,diversity=z['diversity'].mean(),worst=z['diversity'].min(),
                       peak=z['peak'].max(),grad=z['gradient'].max(),seconds=time.perf_counter()-start))
            print(key,round(rows[-1]['seconds'],1),round(rows[-1]['diversity'],3),round(rows[-1]['worst'],3),flush=True)
    mean=.5*(out['1024_0']+out['1024_1'])
    for row in rows:
        half=row['half'];j=row['seed']
        y=out[f'{half}_{j}']
        a=abs(y-mean)
        delta=abs(y-out[f'{half}_{1-j}'])if half else np.zeros_like(a)
        plain=abs(p0[f'{half}_{j}']-mean)
        row.update(repeat=np.sqrt(np.mean(delta**2)),rms=np.sqrt(np.mean(a*a)),p50=np.median(a),
                 p90=np.quantile(a,.9),p99=np.quantile(a,.99),high=a.max(),over01=np.sum(a>.01),
                 over05=np.sum(a>.05),uncentered=np.sqrt(np.mean(plain**2)))
    write(f'laplace_precision_{kind}',rows)
    archive(CACHE/f'laplace_precision_{kind}.npz',dict(rows=idx,**out))
if __name__=='__main__':trial(sys.argv[1])
