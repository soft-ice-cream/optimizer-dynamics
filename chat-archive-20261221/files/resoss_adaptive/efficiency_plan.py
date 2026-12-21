"""Paired independent physical data and accounting for an efficiency trial."""
from common import *
from period_store import load,dump
N=2048
TEST=8192
LARGE=8192
R=24
CASES=[(m,u)for u in range(R)for m in (1,2,3)]
CACHE=ROOT/'efficiency_cache'
MODELS=ROOT/'efficiency_models'
SCORES=ROOT/'efficiency_scores'
def seed(m,u,dev=False):
    if dev:return 1756000000+m*200000+(u+1)*30000
    return 1770000000+m*2500000+u*70000
def src(m,u,dev=False):return CACHE/f'{"dev" if dev else "trial"}_{m}_{u}.npz'
def models(m,u):return MODELS/f'r_{m}_{u}.npz'
def scores(m,u):return SCORES/f'r_{m}_{u}.npz'
def select(x,n):
    d={k:v[:n] for k,v in x.items()if isinstance(v,np.ndarray)and v.ndim and len(v)>=n}
    d.update(m=int(x['m']),seed=int(x['seed']),amp=float(x['amp']),y={k:v[:n]for k,v in x['y'].items()})
    return d
def pack(train,test):
    def flat(v):
        return {**{k:x for k,x in v.items()if k!='y'},**{'y_'+k:x for k,x in v['y'].items()}}
    return dict(train=flat(train),test=flat(test))
def read_data(path,which='train'):
    d=load(path)[which]
    return dict(y={k[2:]:v for k,v in d.items()if k.startswith('y_')},
                **{k:v for k,v in d.items()if not k.startswith('y_')})
def generate(dev=False):
    import efficiency_data as ed
    if dev:cases=[(m,u)for u in range(3)for m in (3,2,1)]
    else:cases=CASES
    for m,u in cases:
        if src(m,u,dev).exists():continue
        t=time.perf_counter()
        s=seed(m,u,dev)
        a=ed.train_set(N,LARGE,m,s)
        b=ed.build(TEST,m,s+12000,'test')
        dump(src(m,u,dev),pack(a,b))
        print(m,u,round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':generate('--dev'in sys.argv)
