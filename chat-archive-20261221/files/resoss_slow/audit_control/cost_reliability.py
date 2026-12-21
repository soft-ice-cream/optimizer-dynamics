"""Train-start only. Matched future noise path and cost comparison, with no network training."""
from pathlib import Path
import os,sys,time,json,platform,hashlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
HERE=Path(__file__).resolve().parent
PHYS=HERE.parent/'physics'
sys.path.insert(0,str(PHYS))
from step_control import step,orbit,shift
from control import gradient,labels,H
from generate import simulate,WORK,EPS
from audit_control.cartesian import surrogate
N=256
REPS=96
BLOCK=32
OFFSET=4096
OPTIONS={'linear':dict(sksteps=0),'step':dict(stepfn=step),'raw3':dict(sksteps=3),
         'raw4':dict(sksteps=4),'raw8':dict(sksteps=8)}
NAMES=('one','two','three','orbit',*OPTIONS)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def block(states,grid,seed,j,warm=False):
    n=len(states['start'])
    var={}
    r=REPS if not warm else 8
    p={k:np.repeat(v,r,axis=0) for k,v in states.items()}
    z=p.pop('start').astype(complex)
    p.update(q=np.sqrt(2.)*z.real,p=-np.sqrt(2.)*z.imag)
    costs={};scores={};means={}
    def sample(k):
        rng=np.random.default_rng(k+1)
        u=simulate(p,k,frames=1+max(grid))[:,grid]
        eta=p['sigma'][:,None]*(rng.normal(size=u.shape)+1j*rng.normal(size=u.shape))
        return labels(u+eta),eta
    t=time.perf_counter()
    scores['one'],noise=sample(seed)
    costs['one']=time.perf_counter()-t
    t=time.perf_counter()
    b,_=sample(seed+2)
    scores['two']=.5*(scores['one']+b)
    costs['two']=costs['one']+time.perf_counter()-t
    t=time.perf_counter()
    c,_=sample(seed+4)
    scores['three']=(scores['one']+b+c)/3.
    costs['three']=costs['two']+time.perf_counter()-t
    # Randomly rotate control order. All use the same first response and both of its noise streams.
    order=np.random.default_rng(239371+j).permutation(['orbit',*OPTIONS]).tolist()
    for name in order:
        t=time.perf_counter()
        rng=np.random.default_rng(seed)
        if name=='orbit':
            curve=orbit(p,z,eps=EPS,grid=grid)
            m,draw=surrogate(p,z,rng,noise,eps=EPS,trajectory=curve,grid=grid)
            delta=m-draw
        else:
            delta=shift(p,z,rng,noise,eps=EPS,grid=grid,**OPTIONS[name])
        scores[name]=scores['one']+delta
        costs[name]=costs['one']+time.perf_counter()-t
    # Same fixed coefficients for all methods at every start, computed independently of sampled futures.
    A,B,C=m.transpose(2,0,1)
    g0=(C-B*A.conj())/(1-abs(A)**2+.02)
    d0=B-g0*A
    def cube(a):return a.reshape(n,r,*a.shape[1:])
    def stats(a):return cube(a).var(1,ddof=1)
    results={}
    for k,v in scores.items():
        assert np.isfinite(v).all(),k
        diff=v-scores['one']
        results[k]=dict(var=stats(v),grad=stats(gradient(v,d0,g0)),
                        grad0=stats(gradient(v,0.,0.)),dm=cube(diff).mean(1),dv=stats(diff))
    return costs,results
def run(grid,seed,tag):
    with np.load(WORK/'hidden_train.npz') as f:
        sl=slice(OFFSET,OFFSET+N)
        states={k:f[k][sl] for k in f.files if k!='clean'}
        states['start']=f['clean'][sl,H-1].astype(complex)
    block({k:v[:4] for k,v in states.items()},grid,seed+900,0,True)
    out=[]
    for j in range(N//BLOCK):
        batch={k:v[j*BLOCK:j*BLOCK+BLOCK] for k,v in states.items()}
        out.append(block(batch,grid,seed+j*10,j))
        print(tag,j+1,'/',N//BLOCK,flush=True)
    costs={k:[t[k]/(BLOCK*REPS) for t,_ in out] for k in NAMES}
    times={k:float(np.median(costs[k])) for k in NAMES}
    joined={k:{u:np.concatenate([r[k][u] for _,r in out],axis=0) for u in out[0][1][k]} for k in NAMES}
    masks={'all':np.ones(N,bool)}
    for i in (0,1):
        masks[f'shared{i}']=states['shared']==i
        masks[f'coupled{i}']=states['nonlinear']==i
        for u in (0,1):
            masks[f'shared{i}_coupled{u}']=(states['shared']==i)&(states['nonlinear']==u)
    # Time ratios use the mixed-batch timing of these same initial states for every group.
    # Report both cost-adjusted efficiency and physical variances separately.
    rows={}
    for group,mask in masks.items():
        base=joined['one']
        times0=times['one']
        groupstats={}
        for k in NAMES:
            a=joined[k]
            dm=a['dm'][mask];dv=a['dv'][mask]
            err=np.abs(dm.mean(0))
            se=np.sqrt(dv.sum(0)/REPS)/mask.sum()
            data=dict(delta_max=float(err.max()),max_standardized=float((err/np.maximum(se,1.e-15)).max()),
              delta_bias2=float((np.abs(dm)**2-dv/REPS).mean()))
            for field in ('var','grad','grad0'):
                v=a[field][mask]
                value=float(v.mean())
                data[field]=value
                data[field+'_by_h']=v.mean((0,2)).tolist()
                data[field+'_eff']=float(base[field][mask].mean()/value*times0/times[k])
            data['var_components']=a['var'][mask].mean((0,1)).tolist()
            groupstats[k]=data
        rows[group]=dict(n=int(mask.sum()),methods=groupstats)
    # Cluster bootstrap on initial states, conditional on fixed timer ratios.
    tally=np.random.default_rng(seed+305).multinomial(N,np.ones(N)/N,size=10000).astype(float)
    contrast=[]
    for field in ('var','grad'):
        avg={k:joined[k][field].mean((1,2)) for k in NAMES}
        boot={k:tally@v/N for k,v in avg.items()}
        for b in NAMES:
            if b=='step':continue
            m=avg['step'];v=avg[b]
            ratio=float(m.mean()/v.mean())
            interval=np.quantile(boot['step']/boot[b],[.025,.975])
            contrast.append(dict(field=field,baseline=b,ratio=ratio,ci=interval.tolist(),better=int((m<v).sum()),
             efficiency=times[b]/times['step']/ratio,eff_ci=(times[b]/times['step']/interval[::-1]).tolist()))
    files=[PHYS/(k+'.py') for k in ['step_control','generate','orbit','control']]+[HERE/(k+'.py') for k in ['cartesian','piecewise','deterministic']]
    stats=dict(n=N,offset=OFFSET,reps=REPS,block=BLOCK,seed=seed,grid=grid.tolist(),eps=EPS,
               python=sys.version,numpy=np.__version__,threads=threadpool_info(),
               hashes={p.name:digest(p) for p in files},times_s=times,all_times_s=costs,
               rows=rows,paired=contrast)
    np.savez_compressed(HERE/f'cost_{tag}_starts.npz',index=np.arange(OFFSET,OFFSET+N),
        shared=states['shared'],coupled=states['nonlinear'],
        **{k+'_'+q:joined[k][q].mean((1,2)) for k in NAMES for q in ('var','grad')})
    (HERE/f'cost_{tag}.json').write_text(json.dumps(stats,indent=2))
    for k,r in rows['all']['methods'].items():
        print(tag,k,'var %.6g grad %.6g time %.3f us eff %.4g %.4g bound %.3f'%(
            r['var'],r['grad'],times[k]*1.e6,r['var_eff'],r['grad_eff'],r['max_standardized']),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(np.array([1,2,4,8]),685100,'short')
        # Four-step unguarded integration fails on the long grid. Use cost_stability.py
        # followed by cost_long.py to record the failed runs and the guarded sensitivity.
        if '--repeat-long-failure' in sys.argv:run(np.array([5,10,20,40]),686100,'long')
