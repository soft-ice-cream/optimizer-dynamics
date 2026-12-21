"""Joint calibration and score tables using only additive sufficient statistics."""
from predict import *
from scipy.optimize import minimize
from scipy.stats import binom,binomtest
POLICIES=['full','single','double','both','robust']
METHODS=NETS+['blend'+str(s) for s in SEEDS]+['common_bank','common_point','common_mid','physical_bank','physical_point','physical_mid','limited']
SPLITS=('cal','altcal','test','shift')

def quant(a,q):
    # Fractional tail mass for non-integer q*n.
    z=np.sort(a)[::-1]
    w=len(z)*q
    n=int(w)
    return float((z[:n].sum()+(w-n)*z[n])/w)

def fit_blends():
    with np.load(WORK/'nets_val.npz') as f:b,d=f['b'],f['d'].astype('d')
    y=read('val')['y']
    result={};rows=[]
    for seed in SEEDS:
        z=d[:,[NETS.index(l+str(seed)) for l in LABELS]]
        G=z@z.transpose(0,2,1)/H
        r=np.einsum('bmt,bt->bm',z,y-b)/H
        def losses(x):return (x*(G@x-2*r)).sum(1)
        def slack(x):
            a=losses(x)
            return np.array([1.-x.sum(),1-1000*np.maximum(a,0.).mean(),1-quant(a,.01)/.08])
        solves=[]
        for x0 in (np.zeros(4),np.ones(4)/8,np.array([0.,0.,.5,.1])):
            v=minimize(lambda x:losses(x).mean(),x0,method='SLSQP',bounds=[(0.,1.)]*4,
                       constraints=[dict(type='ineq',fun=slack)],options=dict(maxiter=600,ftol=1.e-11))
            x=v.x.clip(0.,1.)
            if slack(x).min()>=-2.e-6:solves.append(x)
        x=min([np.zeros(4),*solves],key=lambda a:losses(a).mean())
        x=x*(1-3.e-6)
        assert slack(x).min()>=-1.e-9
        result['blend'+str(seed)]=x.tolist()
        v=losses(x)
        rows.append(dict(seed=seed,**dict(zip(LABELS,x)),positive=np.maximum(v,0).mean(),
                         cvar=quant(v,.01),gain=-100*v.mean()/np.mean((b-y)**2)))
    (OUT/'blends.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    write('validation_mix',rows)
    return result

def prepare(split,weights):
    data=read(split)
    with np.load(WORK/f'nets_{split}.npz') as f:b,d=f['b'],f['d']
    with np.load(WORK/f'phys_{split}.npz') as f:phys=dict(f)
    labels=[data['y']]
    vals=dict(pos=data['pos'])
    if split in ['test','shift']:
        with np.load(WORK/f'truth_{split}.npz') as f:
            labels.append(f['clean'])
            vals['mirror']=f['mirror']
    if split=='test':
        ix=np.concatenate([np.flatnonzero(data['pos']==p)[:2] for p in POS])
        cases={k:v[ix] for k,v in data.items()}
        cases.update(ix=ix,history=b[ix],clean=labels[1][ix],physical=phys['history'][ix])
    for name in METHODS:
        base=phys['history'] if name.startswith('physical') else b
        if name in NETS:u=d[:,NETS.index(name)].astype(float)
        elif name.startswith('blend'):
            u=sum(g*d[:,NETS.index(m+name[5:])].astype(float) for m,g in zip(LABELS,weights[name]))
        elif name=='limited':u=limited(b,d[:,NETS.index('joint273')].astype(float))
        else:
            key='bank' if name=='common_bank' else name.replace('physical_','')
            u=phys[key]-base
        v=[np.mean(u*u,1)]
        for y in labels:v.extend([np.mean(u*(y-base),1),np.mean((y-base)**2,1)])
        vals[name]=np.column_stack(v)
        if split=='test':cases[name]=u[ix]
    np.savez_compressed(OUT/f'{split}.npz',**vals)
    if split=='test':np.savez_compressed(OUT/'samples.npz',**cases)

def stats(split):
    with np.load(OUT/f'{split}.npz') as f:return dict(f)

def upper(v,t):
    a,b=v[:,:2].T
    z=np.sqrt(b*b+a*t)
    out=np.ones(len(v))
    ix=(b>=0)&(a>0)
    out[ix]=(z[ix]+b[ix])/a[ix]
    ix=b<0
    out[ix]=t/(z[ix]-b[ix])
    return out.clip(0.,1.)

def delta(v,g,clean=False):return g*(g*v[:,0]-2*v[:,3 if clean else 1])

def order(v,t,p,d):
    k=int(binom.ppf(d,len(v),p))
    assert binom.cdf(k-1,len(v),p)<=d<binom.cdf(k,len(v),p)
    return (float(np.partition(upper(v,t),k-1)[k-1]) if k else 0.),k

def empirical(v):
    left,right=0.,1.
    if quant(delta(v,1.),.01)<=.10:return 1.
    for _ in range(48):
        g=(left+right)/2
        if quant(delta(v,g),.01)>.10:right=g
        else:left=g
    return left

def fit():
    c,a=stats('cal'),stats('altcal')
    scales={};table=[]
    for name in METHODS:
        s=dict(full=1.)
        for policy in POLICIES[1:]:
            seen=[('cal',c[name])]
            if policy=='robust':seen.append(('altcal',a[name]))
            alpha=.05/(len(seen)*(1 if policy=='single' else 2))
            g=1.
            for split,v in seen:
                r1,k1=order(v,.02,.05,alpha)
                r2,k2=order(v,.10,.01,alpha) if policy!='single' else (1.,0)
                rc=empirical(v) if policy in ('both','robust') else 1.
                g=min(g,r1,r2,rc)
                table.append(dict(method=name,policy=policy,split=split,alpha=alpha,rank1=k1,rank2=k2,
                                  moderate=r1,severe=r2,empirical=rc,local=min(r1,r2,rc)))
            s[policy]=g
        scales[name]=s
    write('calibration',table)
    (OUT/'scales.json').write_text(json.dumps(scales,indent=2),encoding='utf8')
    return scales

def metrics(base,x,ci=False):
    n=len(x)
    z=dict(n=n,base=base.mean(),mse=(base+x).mean(),gain=-100*x.mean()/base.mean(),
        worse=(x>1.e-10).mean(),positive=np.maximum(x,0.).mean(),cvar=quant(x,.01),
        maximum=x.max(),stoploss=np.maximum(x-.02,0.).mean())
    for name,t in [('moderate',.02),('severe',.10)]:
        count=int((x>t+1.e-12).sum())
        z[name]=count/n
        z[name+'_n']=count
        if ci:
            interval=binomtest(count,n).proportion_ci()
            z[name+'_low']=interval.low
            z[name+'_high']=interval.high
    return z

def report(scales,cert):
    table=[];groups=[];pairs=[]
    for split in ('test','shift'):
        s=stats(split)
        mlist=[(name,policy,g) for name in METHODS for policy,g in scales[name].items()]
        mlist.append(('limited','certified',cert))
        for clean in [False,True]:
            losses={}
            for name,pol,g in mlist:
                a=s[name]
                b=a[:,4 if clean else 2]
                x=delta(a,g,clean)
                losses[name,pol]=x
                row=dict(split=split,target='clean' if clean else 'observed',method=name,policy=pol,scale=g)
                table.append(dict(**row,**metrics(b,x,True)))
                if not clean and name in ['joint273','tail273','square273','limited','blend273','common_point']:
                    for key in ('pos','mirror'):
                        for value in np.unique(s[key]):
                            ix=s[key]==value
                            groups.append(dict(**row,group=key,value=value,**metrics(b[ix],x[ix])))
            if not clean:
                pairs+=bootstrap(split,losses,s['joint273'][:,2])
    write('summary',table);write('groups',groups);write('paired',pairs)
    for r in table:
        if r['split']=='test' and r['target']=='observed' and (r['method'].endswith('273') or r['method'] in ['limited','common_point','physical_point']) and r['policy'] in ['single','both','certified']:
            print(r['method'],r['policy'],*[round(float(r[k]),5) for k in ['scale','mse','gain','moderate','severe','cvar']])

def bootstrap(split,loss,b):
    rng=np.random.default_rng(459981)
    comps=[(('joint273','both'),(s,p)) for s,p in [('tail273','single'),('tail273','both'),('joint273','single'),
           ('square273','both'),('mse273','both'),('common_point','both')]]
    comps.extend([(('limited','certified'),('tail273','single')),(('limited','certified'),('joint273','both')),
                  (('blend273','both'),('joint273','both'))])
    keys=list(dict.fromkeys(k for pair in comps for k in pair))
    n=len(b);count=n//100
    res={k:[] for k in keys}
    for i in range(60):
        ix=rng.integers(0,n,size=(50,n))
        base=b[ix].mean(1)
        for k in keys:
            x=loss[k][ix]
            res[k].append(np.column_stack((base+x.mean(1),(x>.02+1e-12).mean(1),
                      (x>.1+1e-12).mean(1),np.partition(x,-count,axis=1)[:,-count:].mean(1))))
    res={k:np.vstack(v) for k,v in res.items()}
    rows=[]
    for left,right in comps:
        a=res[left];c=res[right]
        diff=a-c
        diff[:,0]=-100*diff[:,0]/c[:,0]
        v=loss[left];w=loss[right]
        vals=[100*(w-v).mean()/(w+b).mean(),(v>.02+1e-12).mean()-(w>.02+1e-12).mean(),
              (v>.10+1e-12).mean()-(w>.10+1e-12).mean(),quant(v,.01)-quant(w,.01)]
        for j,key in enumerate(['relative_gain','moderate_diff','severe_diff','cvar_diff']):
            lo,hi=np.percentile(diff[:,j],[2.5,97.5])
            rows.append(dict(split=split,left='/'.join(left),right='/'.join(right),
                         measure=key,value=vals[j],low=lo,high=hi))
    return rows

if __name__=='__main__':
    weights=fit_blends()
    for split in SPLITS:prepare(split,weights)
    scales=fit()
    cert=json.loads((OUT/'certificate.json').read_text())['gamma']
    report(scales,cert)
