"""Fourth-order cross-channel contrasts robust to colored proper Gaussian noise.

Only historical observations are read. Group labels enter descriptive
normalization and group-level resampling, never a deployed predictor.
"""
from rotorx_report import confidence, exact, holm, boot
from rotorx_core import *
from itertools import combinations, combinations_with_replacement
DESIGNS=((1,2),(1,3),(1,4),(2,3))
STANDARD=('j12','j23','gap')
REMOVAL=('pseudo','window')
TAGS=('rotor','d10','d30')
def pairs(s):return np.array(list(combinations(range(s),2)),int).T
def pair_product(z,ell,t):
    i,j=pairs(z.shape[-2])
    plus=z[...,t+ell];minus=z[...,t-ell]
    return .5*(plus[...,i,:]*minus[...,j,:]+plus[...,j,:]*minus[...,i,:])
def contrasts(z,ell,k,width=None):
    """One result per history and unordered transducer pair."""
    half=ell+k if width is None else width
    if not (0<ell<k and ell+k<=half and 2*half<z.shape[-1]):raise ValueError('lag')
    t=np.arange(half,z.shape[-1]-half)
    a=pair_product(z,0,t)
    b=pair_product(z,ell,t)
    c=pair_product(z,k,t)
    d=pair_product(z,k-ell,t)
    e=pair_product(z,k+ell,t)
    v=b*c.conj()-.5*a*(d+e).conj()
    return np.mean(v.real,axis=-1)
def measures(z):
    if z.shape[-1]<11:raise ValueError('history too short')
    out={f'j{a}{b}':contrasts(z,a,b)for a,b in DESIGNS}
    out['gap']=out['j23']-contrasts(z,1,2,5)
    out['pseudo']=out['j14']-out['gap']
    out['window']=out['gap']+6.*out['pseudo']
    return out
def interleaved(z):
    """Signed lag contrast on alternating triplets with disjoint endpoints."""
    phase=unit(z)
    d=(phase[...,4:]*phase[...,2:-2].conj()**2*phase[...,:-4]).imag
    x,y=pairs(d.shape[-2]);i=np.r_[x,y];j=np.r_[y,x]
    rows={}
    for lag in (1,3):
        a=d[...,i,:-lag]
        b=d[...,j,lag:]
        c=np.einsum('natk,nbtk->nab',a,b)/(a.shape[-2]*a.shape[-1])
        rows[lag]=.5*(c+c.transpose(0,2,1))
        assert not set((-2,0,2))&set((lag-2,lag,lag+2))
    return .5*(rows[1]-rows[3]),rows
def scale(z,ids):
    """Leave out the whole acquisition when forming a local power scale."""
    g,index,n=np.unique(ids,return_counts=True,return_inverse=True)
    if np.min(n)<3:raise ValueError('group size')
    index=index.ravel()
    a=np.mean(abs(z)**2,axis=-1)
    sum0=np.zeros((len(g),*a.shape[1:]))
    np.add.at(sum0,index,a)
    q=(sum0[index]-a)/(n[index,None,None]-1.)
    assert np.min(q)>0.
    return np.sqrt(q)
def observed(tag):
    from rotorx_multi_pre import records
    vectors=[]
    for m in (2,3,4):
        d=records(tag,m)
        if m==2:ref=d;vectors.append(d['hist'][:,:,:,0])
        for s in ('ids','note','condition','frequency','source'):
            assert np.array_equal(ref[s],d[s])
        assert np.array_equal(ref['hist'][:,:,:,0],d['hist'][:,:,:,0])
        vectors.append(d['hist'][:,:,:,1])
    z=np.stack(vectors,axis=1)
    assert len(z)==1200 and z.shape[1:]==(4,4,12)and np.min(abs(z))>0.
    return z,ref['ids'],ref['note']
def run(tag):
    z,ids,note=observed(tag)
    s=scale(z,ids)
    out=dict(ids=ids,records=note)
    for k,a in measures(z/s[...,None]).items():out['scaled_'+k]=a
    for k,a in measures(z).items():out['raw_'+k]=a
    diff,lag=interleaved(z)
    for h in (1,3):out['lag'+str(h)]=lag[h]
    out['interleaved']=diff
    out['scale']=s
    archive(SAVE/f'cumulant_{tag}.npz',out,True)
def summary(tag):
    obs=load(SAVE/f'cumulant_{tag}.npz')
    ids=obs['ids']
    groups,j,n=np.unique(ids,return_inverse=True,return_counts=True)
    assert len(groups)==24 and np.all(n==50)and len(set(obs['records']))==1200
    j=j.ravel()
    rows=[];hist=[];specific=[];main=[];secondary=[];extra=[]
    def stats(key,m,left,right,x):
        v=np.bincount(j,weights=x)/n
        for q,g in enumerate(groups):hist.append(dict(key=key,m=m,first=left,second=right,group=g,mean=v[q]))
        lo,hi=confidence(v)
        a=dict(key=key,m=m,first=left,second=right,mean=v.mean(),low=lo,high=hi,median=np.median(v),
             wins=(v>0).sum(),p=exact(v),holm='',**boot(groups,v))
        rows.append(a)
        return a
    for name,x in obs.items():
        if name.startswith(('scaled_','raw_')):
            for m in range(4):
                result=stats(name,m+1,m+1,m+1,x[:,m].mean(1))
                if name.startswith('scaled_')and name[7:]in STANDARD:main.append(result)
                if name.startswith('scaled_')and name[7:]in REMOVAL:extra.append(result)
                for k,(s,t)in enumerate(pairs(4).T):
                    v=np.bincount(j,weights=x[:,m,k])/n
                    specific.append(dict(key=name,m=m+1,i=s,j=t,mean=v.mean(),wins=(v>0.).sum()))
        if name in ('interleaved','lag1','lag3'):
            for m,k in combinations_with_replacement(range(4),2):
                result=stats(name,(m+1)*10+k+1,m+1,k+1,x[:,m,k])
                if name=='interleaved':secondary.append(result)
    assert len(main)==12 and len(secondary)==10 and len(extra)==8
    holm(main);holm(secondary);holm(extra)
    for k,table in [('main',main),('cross',secondary),('extra',extra),('all',rows),('groups',hist),('sensors',specific)]:
        write(f'cumulant_{tag}_{k}',table)
    print(tag,'J',[(r['key'],r['m'],round(r['mean'],6),round(r['holm'],5))for r in main],flush=True)
    print(tag,'cross',[(r['m'],round(r['mean'],6),round(r['holm'],5))for r in secondary],flush=True)
    print(tag,'extra',[(r['key'],r['m'],round(r['mean'],6),round(r['holm'],5))for r in extra],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or TAGS:
        if not (SAVE/f'cumulant_{tag}.npz').exists():run(tag)
        summary(tag)
