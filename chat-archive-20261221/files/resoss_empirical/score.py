"""Quadratic sufficient statistics, independent post-training calibration and reporting."""
from data import *
from scipy.stats import binom,binomtest
NAMES=['fir','mse273','tail273','mse419','tail419','mse991','tail991','phistory',
       'bank','point','mid','phys_bank','phys_point','phys_mid']
POLICIES=['full','global','group','pooled','noise_global','noise_group']

def assemble(split):
    d=read(split)
    with np.load(WORK/f'net_{split}.npz') as f:net=dict(f)
    with np.load(WORK/f'phys_{split}.npz') as f:phys=dict(f)
    labels={'record':d['y']}
    out=dict(pos=d['pos'])
    if split in ('test','shift'):
        with np.load(WORK/f'truth_{split}.npz') as f:
            labels['clean']=f['clean']
            out['mirror']=f['mirror']
            out['cut']=f['cut']
    for name in NAMES:
        b=phys['history'] if name.startswith('phys_') else net['history']
        pred=net[name] if name in net else phys['history' if name=='phistory' else name.replace('phys_','')]
        u=pred-b
        vals=[np.mean(u*u,1)]
        for target,y in labels.items():
            vals.extend([np.mean(u*(y-b),1),np.mean((y-b)**2,1)])
        out[name]=np.column_stack(vals)
    np.savez_compressed(OUT/f'scores_{split}.npz',**out)
    if split=='test':
        ix=np.concatenate([np.flatnonzero(d['pos']==s)[:2] for s in POS])
        batch={k:v[ix] for k,v in d.items()}
        batch['clean']=labels['clean'][ix]
        np.savez_compressed(OUT/'sample.npz',**batch,ix=ix,**{k:v[ix] for k,v in net.items()},
                  **{'phy_'+k:v[ix] for k,v in phys.items()})

def stats(s):
    with np.load(OUT/f'scores_{s}.npz') as f:return dict(f)

def cap(v):
    A,R=v[:,:2].T
    root=np.sqrt(R**2+A*TOL)
    g=np.ones_like(A)
    plus=(R>=0)&(A>0)
    minus=R<0
    g[plus]=(root[plus]+R[plus])/A[plus]
    g[minus]=TOL/(root[minus]-R[minus])
    return g.clip(0,1)

def rank(n,p,delta):
    k=int(binom.ppf(delta,n,p))
    assert binom.cdf(k-1,n,p)<=delta<=binom.cdf(k,n,p)
    return k

def fit():
    # No test data or clean labels are read here.
    c,g=stats('cal'),stats('groupcal')
    result={};rows=[]
    for name in NAMES:
        v=cap(c[name])
        a=cap(g[name])
        item={'full':1.}
        for policy in POLICIES[1:]:
            by=policy.endswith('group')
            p=.025 if 'noise' in policy else .05
            delta=.05/(len(POS) if by else 1.)
            vals=[]
            for pos in (POS if by else [None]):
                x=a[g['pos']==pos] if by else (a if policy=='pooled' else v)
                k=rank(len(x),p,delta)
                value=float(np.sort(x)[k-1]) if k>0 else 0.
                vals.append(value)
                rows.append(dict(method=name,policy=policy,pos=pos,n=len(x),limit=p,rank=k,
                       nominal_binomial_tail=binom.cdf(k-1,len(x),p),scale=value))
            item[policy]=vals if by else vals[0]
        result[name]=item
    (OUT/'scales.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    write('calibration',rows)
    return result

def evaluate(d,name,policy,scales,clean=False):
    z=scales[name][policy]
    factor=np.asarray(z)[np.searchsorted(POS,d['pos'])] if isinstance(z,list) else np.full(len(d['pos']),z)
    ix=3 if clean else 1
    a=d[name][:,0];r,b=d[name][:,ix:ix+2].T
    extra=factor*(factor*a-2*r)
    return b,extra,factor

def row(b,x,s,mask,full):
    diff=x[mask]
    base=b[mask]
    n=len(base)
    exceed=diff>TOL+1e-12
    z=dict(n=n,scale=s[mask].mean(),base=base.mean(),mse=(diff+base).mean(),
           gain=-100*diff.mean()/base.mean(),violation=exceed.mean(),count=exceed.sum(),
           worse=(diff>1.e-10).mean(),positive=np.maximum(diff,0).mean(),
           worst1=np.sort(diff)[-int(np.ceil(n*.01)):].mean())
    if full:
        ci=binomtest(exceed.sum(),n).proportion_ci()
        z.update(low=ci.low,high=ci.high)
    return z

def report(scales):
    table=[];groups=[];pairs=[]
    for split in ['test','shift']:
        d=stats(split)
        n=len(d['pos'])
        idx=np.ones(n,bool)
        group=[('pos',v,d['pos']==v) for v in POS]+[('mirror',v,d['mirror']==v) for v in (False,True)]
        for clean in (False,True):
            metric='clean' if clean else 'record'
            for name in NAMES:
                for policy in POLICIES:
                    b,x,s=evaluate(d,name,policy,scales,clean)
                    info=dict(split=split,target=metric,method=name,policy=policy)
                    table.append(dict(**info,**row(b,x,s,idx,True)))
                    for key,label,ix in group:
                        groups.append(dict(**info,group=key,value=label,**row(b,x,s,ix,False)))
            def mse(name,policy):
                base,excess,_=evaluate(d,name,policy,scales,clean)
                return base+excess
            methods=[('history','full'),('phistory','full'),('mse273','global'),('mse273','group'),
                    ('tail273','global'),('tail273','group'),('phys_point','global'),('phys_point','group'),
                    ('phys_bank','global'),('tail273','noise_group'),('tail273','pooled'),('tail273','full'),
                    ('point','global'),('point','group'),('fir','group')]
            loss=np.column_stack([evaluate(d,'tail273','full',scales,clean)[0] if name=='history'
                          else mse(name,policy) for name,policy in methods])
            rng=np.random.default_rng(36097)
            means=np.vstack([loss[rng.integers(0,n,(80,n))].mean(1) for i in range(50)])
            for j,k in [(4,0),(4,2),(5,0),(5,3),(4,1),(4,6),(5,7),(4,8),(9,0),(5,10),(5,4),(4,12),(5,13),(5,14),(11,0)]:
                lo,hi=np.percentile(100*(1-means[:,j]/means[:,k]),[2.5,97.5])
                pairs.append(dict(split=split,target=metric,left=':'.join(methods[j]),right=':'.join(methods[k]),
                       gain=100*(1-loss[:,j].mean()/loss[:,k].mean()),low=lo,high=hi))
    write('summary',table)
    write('subgroups',groups)
    write('paired',pairs)
    for v in table:
        if v['split']=='test' and v['target']=='record' and v['policy'] in ['full','global','group']:
            print(v['method'],v['policy'],*[round(float(v[k]),4) for k in ['scale','mse','gain','violation','worst1']])

if __name__=='__main__':
    for name in ('cal','groupcal'):assemble(name)
    scales=fit()
    for name in ('test','shift'):assemble(name)
    report(scales)
