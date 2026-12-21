from cost_adapt import *
from confirm_test import compare,direct
from collections import defaultdict
CONFIG=[
 ('short','paired',256,0),('short','plain',512,0),('short','direct',1280,0),
 ('medium','paired',1024,0),('medium','plain',2304,0),('medium','direct',5120,0),
 ('long','paired',8192,192),('long','plain',20480,192),('long','plain_more',16384,320),('long','direct',18432,480)]
DEST=ROOT/'timefit'
def run():
    DEST.mkdir(exist_ok=True)
    rng=np.random.default_rng(37900123)
    log=[]
    # Warm only, not the measured stream
    ms=scale_cost()
    for m in ['paired','direct','plain']:train_timed(512,37910000,m,37912000,ms)
    start=time.perf_counter()
    for i in range(24):
        order=[c for c in CONFIG if c[0]!='long' or i<12]
        for idx in rng.permutation(len(order)):
            band,name,n,steps=order[idx]
            key=f'{band}_{name}'
            seed=38000000+i*40000
            t0=time.perf_counter()
            ms=scale_cost()
            dt=time.perf_counter()-t0
            w,l,t=train_timed(n,seed,name.split('_')[0],39000000+i*100,ms,'nn' if steps else 'ridge',steps=steps)
            log.append(dict(rep=i,band=band,method=name,key=key,n=n,steps=steps,standardize=dt,seconds=dt+t['total'],lam=l,**t))
            if steps:np.savez_compressed(DEST/f'{key}_{i}.npz',*w,scale=l)
            else:np.savez_compressed(DEST/f'{key}_{i}.npz',w=w,scale=l)
        save('timefits',log)
        print('timing',i,round(time.perf_counter()-start,2),flush=True)
def evaluate():
    pars={}
    ms=scales()
    for q in table('timefits'):
        k=q['key'];i=int(q['rep'])
        with np.load(DEST/f'{k}_{i}.npz') as f:
            w=f['w'] if 'w' in f else [f['arr_'+str(j)] for j in range(6)]
            pars[k,i]=(w,float(f['scale']))
    for j,tag in enumerate(('std','stress')):
        terms=defaultdict(lambda:defaultdict(list))
        for b in range(64):
            z=block(512,40000000+j*100000+b*100,tag,'test')
            xx=ann.norm(z['x'],ms)
            terms['filter24'][0].append(direct(z,z['base']))
            for (k,i),(w,l) in pars.items():
                u=out(xx,w) if k.startswith('long') else ridge_pred(w,z['x'],ms)
                coef=u if k.endswith('direct') else z['base']+l*u
                terms[k][i].append(direct(z,coef))
        np.savez_compressed(ROOT/f'cost_{tag}.npz',**{k:np.stack([r[i] for i in range(len(r))]) for k,r in terms.items()})
def report():
    log=[];tr=table('timefits')
    for tag in ('std','stress'):
        with np.load(ROOT/f'cost_{tag}.npz') as z:
            for k in z.files:
                if k=='filter24':continue
                t=[float(r['seconds']) for r in tr if r['key']==k]
                p=k.split('_')[0]+'_paired'
                a=z[p];x=z[k]
                log.append(dict(case=tag,model=k,n=int(next(q['n'] for q in tr if q['key']==k)),
                    seconds=np.mean(t),median=np.median(t),sd=np.std(t,ddof=1),mse=x.mean(),base=z['filter24'].mean(),
                    **compare(a,x)))
    save('cost_scores',log)
    for q in log:print(q['case'],q['model'],round(q['seconds'],3),round(q['mse'],6),round(q['lo']*1.e6),round(q['hi']*1.e6))
if __name__=='__main__':
    if not '--table' in sys.argv:run();evaluate()
    report()
