"""Shared physical training and blinded test folds. One evaluation per independent seed."""
from common import *
from period_store import dump, load
from posterior_gate import AMP
K=12
TAU=.72
N=2048;LARGE=8192;TEST=8192;R=24
CASES=[(m,u)for u in range(R)for m in (1,2,3)]
DEV=[(m,u)for u in range(4)for m in (3,1,2)]
CACHE=ROOT/'duo_cache'
def seed(m,u,dev=False):
    return (1981000000 if dev else 1990000000)+2000000*m+50000*u
def path(m,u,dev=False):return CACHE/f'{"dev" if dev else "trial"}_{m}_{u:02d}.npz'
def weights(m,u):return ROOT/'duo_models'/f'{m}_{u:02d}.npz'
def result(m,u):return ROOT/'duo_scores'/f'{m}_{u:02d}.npz'
def refined(m,u):return CACHE/f'high_{m}_{u:02d}.npz'
def dev_high(m,u):
    d=read_data(m,u,True,True)
    d.update(load(refined(m,u)))
    return d
def read_data(m,u,train=True,dev=False):
    pre='tr_'if train else 'te_'
    out={k[len(pre):]:v for k,v in load(path(m,u,dev)).items()if k.startswith(pre)}
    assert int(out['seed'])==seed(m,u,dev)+(0 if train else 12000)
    if not train:assert set(out)=={'seed','m','amp','tau','y','theta'}
    return out
def run(split='dev',worker=0,total=1):
    import duo_data as dd
    assert split in ('dev','trial','refine')and 0<=worker<total
    dev=split!='trial'
    for j,(m,u)in enumerate(DEV if dev else CASES):
        dest=refined(m,u)if split=='refine'else path(m,u,dev)
        if j%total!=worker or dest.exists():continue
        s=seed(m,u,dev)
        t=time.perf_counter()
        if split=='refine':
            raw=read_data(m,u,True,True)
            r=dd.build(N,m,s,refine=True)
            for name in r['y']:
                assert np.max(abs(r['y'][name]-raw['y'][name][:N]))<1.e-9
            for name in ('theta','score','score_raw','score_heat','label_prior','label_rb','label_hard'):
                assert np.max(abs(r[name]-raw[name][:N]))<1.e-9
            dump(dest,{k:v for k,v in r.items()if k.startswith('label_')and k not in ('label_hard','label_rb')})
            print(m,u,round(time.perf_counter()-t,2),flush=True)
            continue
        tr=dd.build(LARGE,m,s,refine=not dev)
        te=dd.build(TEST,m,s+12000,'test')
        dump(dest,{p+k:v for p,w in [('tr_',tr),('te_',te)]for k,v in w.items()})
        print(m,u,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
