"""A fresh independent comparison at fixed false-positive targets and multiple record counts."""
from common import *
import integral_test as it
import calibrated_test as cal
import paired_stats as ps
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from scipy.stats import binom
from functools import lru_cache
N=4096
MAX=32768
CLEAN=('old_raw','old_orbit5','analytic','kd_raw','fast')
SHIFT=('old_orbit5','analytic','kd_raw','fast','uncorrected')
DIV=(16,8,4,2,1)
WORKERS=3
@lru_cache(None)
def model(i):
    return it.restore(ROOT/'integral'/('model_'+it.SETTINGS[i][0]+'.npz'))
def grouped(y,n):
    m=y.reshape(-1,n)
    out=[]
    for d in DIV:
        idx=m[:,:n//d]
        out.append(np.sqrt(2.)*idx.real.sum(1)/np.sqrt((abs(idx)**2).sum(1)))
    return np.stack(out,1)
def predict(x,s,i):
    _,eps,lam,n=it.SETTINGS[i]
    tr=model(i)
    base=it.batched(x,i,tr,True)
    base['old_raw']=it.forward(it.representation(x,kind='slim'),tr['models']['old_raw'],tr['norm'])
    clean=np.stack([grouped(base[k],n) for k in CLEAN],-1)
    # Opposed measurement uses the same underlying histories. Recompute per group.
    sign=np.random.default_rng(s+20).choice([-1.,1.],len(x))
    z=it.gain.distort(x,.35*sign)
    a=it.gain.estimate(z,n,tr['amp'])
    p=it.gain.estimate_sign(z,a,tr['sign'])
    u=it.batched(it.gain.distort(z,-a),i,tr,True)
    v=it.batched(it.gain.distort(z,a),i,tr,True)
    q={k:p*u[k]+(1.-p)*v[k] for k in u}
    q['uncorrected']=it.forward_net(it.features(it.coordinates(z,eps,lam)),tr['models']['kd_raw'])
    adj=np.stack([cal.summarize(q[k],n) for k in SHIFT],-1)
    assert clean.shape==(len(x)//n,5,5) and adj.shape==(len(x)//n,5)
    assert np.isfinite(clean).all() and np.isfinite(adj).all()
    return clean,adj
def generate():
    import physical_gpu as phys
    dev='cuda' if phys.torch.cuda.is_available() else 'cpu'
    dst=ROOT/'sizes';dst.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i,(name,eps,lam,n) in enumerate(it.SETTINGS):
            count=N*n//MAX
            for split in range(3):
                start=time.perf_counter();tasks=deque()
                def receive():
                    f,job=tasks.popleft()
                    clean,adjusted=job.result()
                    np.savez_compressed(f,clean=clean,adjusted=adjusted,device=dev)
                for j in range(count):
                    f=dst/f'{name}_{split}_{j:02d}.npz'
                    if f.exists():
                        with np.load(f,allow_pickle=False) as V:
                            assert str(V['device'])==dev and V['clean'].shape==(MAX//n,5,5)
                        continue
                    s=680000000+i*10000000+split*1000000+j*1000
                    X=phys.simulate(MAX,s,eps,split==2,lam,dev)
                    tasks.append((f,pool.submit(predict,X,s,i)))
                    if len(tasks)>=WORKERS+1:receive()
                    if (j+1)%16==0:print(name,split,j+1,round(time.perf_counter()-start,1),flush=True)
                while tasks:receive()
                print('done',name,split,round(time.perf_counter()-start,1),flush=True)
def bank(name,n,split):
    a=[];b=[]
    for j in range(N*n//MAX):
        path=ROOT/'sizes'/f'{name}_{split}_{j:02d}.npz'
        with np.load(path,allow_pickle=False) as obj:
            a.append(obj['clean']);b.append(obj['adjusted'])
    return np.concatenate(a),np.concatenate(b)
def summary():
    stats=[];diff=[]
    ranks=cal.ranks(tasks=90)
    for i,(name,eps,lam,n) in enumerate(it.SETTINGS):
        data=[bank(name,n,t) for t in range(3)]
        for j,d in enumerate([*DIV,0]):
            env='std' if d else 'opposed'
            m=n//d if d else n
            keys=CLEAN if d else SHIFT
            c,u,v=[a[:,j] if d else b for a,b in data]
            assert c.shape==u.shape==v.shape==(N,5)
            for rule,k in ranks.items():
                h=np.sort(c,axis=0)[-k]
                y=u>h;z=v>h
                for q,key in enumerate(keys):
                    f,lo,hi=cal.wilson(y[:,q]);p,a,b=cal.wilson(z[:,q])
                    stats.append(dict(case=name,env=env,n=m,rule=rule,key=key,k=k,threshold=h[q],groups=N,
                       false_positive=f,lo0=lo,hi0=hi,power=p,lo1=a,hi1=b))
                    if key!='kd_raw':
                        main=rule=='simultaneous' and n==m and key in ('old_orbit5','analytic','fast')
                        comp=cal.difference(z[:,keys.index('kd_raw')],z[:,q])
                        diff.append(dict(case=name,env=env,n=m,rule=rule,key='kd_raw',other=key,
                            **comp,primary=int(main),holm=''))
    assert ps.adjust(diff)==18
    assert len(stats)==180
    save('size_stats',stats);save('size_differences',diff)
    record('size_ranks',dict(**ranks,groups=N,guarantees=90,alpha=.05,simultaneous_failure_bound=90*binom.cdf(ranks['simultaneous']-1,N,.05)))
    for row in stats:
        if row['rule']=='simultaneous' and row['key']=='kd_raw':
            print(row['case'],row['env'],row['n'],round(float(row['false_positive']),4),round(float(row['power']),4))
if __name__=='__main__':generate();summary()
