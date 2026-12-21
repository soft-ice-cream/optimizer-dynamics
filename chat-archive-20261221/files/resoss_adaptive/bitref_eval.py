"""Frozen matched bit-only graph comparison, with whole-graph jackknife uncertainty."""
from common import np,save,record,ROOT,time
from bitref_dev import CASES,system,metrics
import node_graph as ng
import bitref as br
import bitref_cycle as cycle
from paired_stats import adjust
from scipy.stats import t as student
from threadpoolctl import threadpool_limits
import numba

K=2048
B=256
BASE=('dft_bp25','cycle_bp70','gn_bp','ep_first','avg_bp')

def auc_jack(y,pred):
    # Count half-ties explicitly. A pair internal to a removed graph is
    # subtracted from both margins and therefore added back once.
    y=y.astype(bool)
    a=np.sort(pred[y]);b=np.sort(pred[~y])
    low=.5*(np.searchsorted(b,pred,side='left')+np.searchsorted(b,pred,side='right'))
    high=len(a)-.5*(np.searchsorted(a,pred,side='left')+np.searchsorted(a,pred,side='right'))
    pos=(y*low).sum(1);neg=((~y)*high).sum(1)
    count=pos.sum()
    assert count==neg.sum()
    wins=pred[:,:,None]-pred[:,None,:]
    mask=y[:,:,None]&(~y)[:,None,:]
    within=(((wins>0.)+.5*(wins==0.))*mask).sum((1,2))
    drop=(count-pos-neg+within)/((len(a)-y.sum(1))*(len(b)-(~y).sum(1)))
    auc=count/(len(a)*len(b))
    pseudo=len(y)*auc-(len(y)-1)*drop
    return auc,pseudo

def uncertainty(point,pseudo):
    se=pseudo.std(ddof=1)/np.sqrt(len(pseudo))
    z=student.ppf(.975,len(pseudo)-1)
    p=2*student.sf(abs(point/se),len(pseudo)-1) if se>0 else float(point==0.)
    return point-z*se,point+z*se,p

def dft(y,eps):
    x=ng.blocks(y,eps)
    return x['z'],x['u'],ng.precision(y,eps)

def gn(y,eps):
    return br._solve(y,eps,ep=False,gram=True)

def avg(y,eps):
    return br.estimate_averaged(y,eps,gram=True)

def fast(y,eps):
    return br.estimate_fast(y,eps,gram=True)

METHODS=(('dft',dft,.25,'dft_bp25'),('cycle',cycle.estimate_gram,.7,'cycle_bp70'),
         ('gn',gn,1.,'gn_bp'),('avg',avg,1.,'avg_bp'),('fast',fast,1.,'fast_bp'),
         ('ep',br.estimate_gram,1.,'ep_bp'))

def case_seed(i,j):
    return 1223000000+100000*i+1000*j

def warm():
    y=np.sign(ng.singletons(8,1222900000)['y'])
    for _,method,_,_ in METHODS:method(y,.06)
    # Check that the direct jackknife agrees with brute-force recomputation.
    g=np.random.default_rng(1222901000)
    lab=g.integers(0,2,(19,13));pred=g.integers(0,9,lab.shape).astype(float)
    p,pseudo=auc_jack(lab,pred)
    for j in range(len(lab)):
        keep=np.arange(len(lab))!=j
        obs=metrics(lab[keep],pred[keep])['auc']
        assert abs((len(lab)*p-(len(lab)-1)*obs)-pseudo[j])<1.e-11

def generate(i):
    n,eps,lam=CASES[i]
    out=ROOT/f'bitref_predictions_{i}.npz'
    if out.exists():
        with np.load(out,allow_pickle=False) as z:
            assert np.array_equal(z['params'],[n,eps,lam,K,B,case_seed(i,0)])
        return
    labels=[];pred={};speed={k:[] for k,*_ in METHODS}
    start=time.perf_counter()
    for b in range(K//B):
        y,a=ng.draw(B,n,case_seed(i,b),eps,lam)
        y=np.sign(y.reshape(-1,12,16))
        labels.append(a)
        for k,method,factor,name in METHODS:
            t=time.perf_counter()
            m,u,G=method(y,eps)
            us=1.e6*(time.perf_counter()-t)/len(y)
            speed[k].append(us)
            s,Q=system(m,u,G,n)
            if k in ('dft','cycle','ep'):
                pred.setdefault(k+'_first',[]).append(lam*s)
            h=ng.edge_posterior(s,Q*factor,lam)
            assert np.isfinite(h).all()
            pred.setdefault(name,[]).append(h)
        if b%2==1:
            print('case',i,'batch',b+1,'seconds',round(time.perf_counter()-start,1),flush=True)
    tmp=out.with_suffix('.partial.npz')
    np.savez_compressed(tmp,params=[n,eps,lam,K,B,case_seed(i,0)],labels=np.concatenate(labels).astype(np.uint8),
        **{'pred_'+k:np.concatenate(v) for k,v in pred.items()},
        **{'time_'+k:v for k,v in speed.items()})
    tmp.replace(out)

def evaluate():
    main=[];effect=[];timing=[]
    for i,(n,eps,lam) in enumerate(CASES):
        with np.load(ROOT/f'bitref_predictions_{i}.npz',allow_pickle=False) as z:
            labels=z['labels'].astype(float)
            assert labels.shape==(K,n*(n-1)//2)
            scores={k[5:]:z[k] for k in z.files if k.startswith('pred_')}
            for k,*_ in METHODS:
                q=z['time_'+k]
                timing.append(dict(case=i,n=n,eps=eps,lam=lam,method=k,graphs=K,batch=B,
                            us_median=np.median(q),us_min=q.min(),us_max=q.max()))
        results={}
        for method,v in scores.items():
            measures=metrics(labels,v)
            p,pseudo=auc_jack(labels,v)
            assert abs(p-measures['auc'])<1.e-12
            lo,hi,_=uncertainty(p,pseudo)
            bce=np.logaddexp(0.,-(2.*labels-1.)*v).mean(1)
            main.append(dict(case=i,n=n,eps=eps,lam=lam,graphs=K,method=method,
                             **measures,auc_low=lo,auc_high=hi))
            results[method]=p,pseudo,bce
        p,x,y=results['ep_bp']
        for key in BASE:
            q,z,w=results[key]
            lo,hi,test=uncertainty(p-q,x-z)
            bl,bh,_=uncertainty((y-w).mean(),y-w)
            effect.append(dict(case=i,n=n,eps=eps,lam=lam,graphs=K,method='ep_bp',other=key,
                delta=p-q,low=lo,high=hi,bce_delta=(y-w).mean(),bce_low=bl,bce_high=bh,
                p=test,primary=1,holm=''))
        print(i,[(k,round(float(t[0]),5)) for k,t in results.items()],flush=True)
    assert adjust(effect)==25
    save('bitref_evaluation',main)
    save('bitref_effects',effect)
    save('bitref_times',timing)

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        warm()
        for i in range(len(CASES)):generate(i)
        evaluate()
