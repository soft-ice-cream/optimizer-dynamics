"""Finite-risk controlled and direct comparisons on skew-prior oscillators."""
from common import np,save,table,sys,time
from scipy.linalg import cho_factor,cho_solve
from gramaudit_sigma_fit import init,FEATS
from gramaudit_beta_data import (CASES,REPS,TRAIN,TEST,MAIN,PILOT,METHODS,REF,
                                BS,assemble,sample,working)
from gramaudit_sigma_results import describe,holm


def gram(x,p):
    z=x.reshape(-1,x.shape[-1])
    return ((z*p.reshape(-1,1)).T@z)/len(p)


def select(data,ix):
    return {k:(v if k in ('prior','large','prob','t')else np.ascontiguousarray(v[...,ix]))
            for k,v in data.items()}


def solve(train,test,b):
    M=gram(train['f'],train['prob'])
    G=gram(test['f'],test['prob'])
    ridge=max(1.e-12,.1*np.trace(M)/len(M))
    B=1.1*M+ridge*np.eye(len(M))
    C=cho_factor(B)
    q0=test['raw'].mean(0)
    q=test['matched'].mean(0)
    y=test['t']
    prob=test['prob']
    prev=test['prior']
    loss=lambda x:np.sum(prob*(x-y)**2)/len(y)
    base=loss(prev)
    row=dict(ridge=ridge,raw_prior=base,raw_large=loss(test['large']),
             clip_prior=loss(prev.clip(-1.,1.)),clip_large=loss(test['large'].clip(-1.,1.)))
    for method in METHODS:
        vector=train[method]
        rhs=vector.mean(0)
        v=-cho_solve(C,rhs)
        pred=prev+b*(test['f']@v)
        var=np.var(vector,axis=0,ddof=1).sum()
        raw=loss(pred)
        clip=loss(pred.clip(-1.,1.))
        extra=b**2*(v@G@v)
        est=base+extra+2.*b*b*q@v
        check=base+extra+2.*b*b*q0@v
        assert abs(raw-check)<5.e-10*(1.+raw)
        assert np.max(abs(B@v+rhs))<1.e-8*(1.+np.max(abs(rhs)))
        row.update({'raw_'+method:raw,'clip_'+method:clip,'cv_'+method:est,
                    'var_'+method:var,'outside_'+method:np.mean(abs(pred)>1.),
                    'norm_'+method:np.linalg.norm(v)})
    assert all(np.isfinite(v)for v in row.values())
    return row


def runone(i,rep,pilot=False):
    a,c,K,m,la=CASES[i]
    seed=PILOT+130*i if pilot else MAIN+3560*i+110*rep
    W=init(seed+100)
    train=assemble(CASES[i],W,seed,True)
    test=assemble(CASES[i],W,seed,False)
    rows=[]
    for name,ix in FEATS.items():
        row=solve(select(train,ix),select(test,ix),la/np.sqrt(K))
        rows.append(dict(i=i,rep=rep,seed=seed,feature=name,a=a,c=c,K=K,m=m,la=la,
                         n=TRAIN,test=TEST,**row))
    return rows


def run(worker):
    pilot=worker=='pilot'
    tic=time.perf_counter()
    rows=[]
    for i in range(len(CASES)):
        if pilot and i not in (0,3,5,6,8,11,13,14):continue
        if not pilot and i%2!=int(worker):continue
        for j in range(1 if pilot else REPS):
            rows+=runone(i,j,pilot)
            if pilot or j%8==7:
                save('gramaudit_beta_fit_'+worker,rows)
                print(i,j,round(time.perf_counter()-tic,1),flush=True)


def check():
    rows=[]
    for i,case in enumerate(CASES):
        a,c,K,m,la=case
        seed=PILOT+2300+130*i
        W=init(seed+100)
        train=sample(case,W,32,seed,True,True)
        test=sample(case,W,32,seed+20,False,True)
        for tag,data in zip(('train','test'),(train,test)):
            row={k:data[k]for k in data if k.endswith('_error')}
            if 'large_error' not in row:row['large_error']=0.
            rows.append(dict(i=i,a=a,c=c,K=K,m=m,la=la,seed=seed,n=32,tag=tag,**row))
        # Independently construct the weighted normal equations by loops.
        for feat,ix in FEATS.items():
            f=train['f'][...,ix]
            direct=sum(p*np.outer(x,x)for v,w in zip(f,train['prob'])for x,p in zip(v,w))/len(f)
            assert np.max(abs(direct-gram(f,train['prob'])))<1.e-11*(1.+np.max(abs(direct)))
    save('gramaudit_beta_fit_check',rows)
    print({k:max(x[k]for x in rows)for k in row},flush=True)


def summary():
    data=table('gramaudit_beta_fit_0')+table('gramaudit_beta_fit_1')
    assert len(data)==len(CASES)*REPS*len(FEATS)
    seen=set()
    for i in range(len(CASES)):
        for j in range(REPS):
            seed=MAIN+3560*i+110*j
            keys={seed+start+k*5+h for start,z in ((0,TRAIN),(20,TEST))
                  for k in range(z//BS)for h in range(3)}
            keys.add(seed+100)
            assert not seen&keys and max(keys)<3180740000
            seen|=keys
    means=[]
    tests=[]
    setups={'main':('mirror','iid'),'support':('binary','raw'),'reference':('dense',*REF)}
    for i,(a,c,K,m,la)in enumerate(CASES):
        for feat in FEATS:
            v=[r for r in data if int(r['i'])==i and r['feature']==feat]
            assert sorted(int(r['rep'])for r in v)==list(range(REPS))
            assert all(int(r['seed'])==MAIN+3560*i+110*int(r['rep'])for r in v)
            col=lambda k:np.array([float(r[k])for r in v])
            meta=dict(i=i,a=a,c=c,K=K,m=m,la=la,feature=feat,reps=REPS,n=TRAIN,test=TEST)
            row=dict(meta)
            for k in list(v[0])[list(v[0]).index('ridge'):]:
                q=col(k)
                row[k]=q.mean()
                row[k+'_se']=q.std(ddof=1)/np.sqrt(REPS)
            means.append(row)
            for fam,methods in setups.items():
                for method in methods:
                    direct=col('raw_'+method)-col('raw_matched')
                    clip=col('clip_'+method)-col('clip_matched')
                    if method in REF:
                        diff=direct
                        var=0.
                    else:
                        diff=col('cv_'+method)-col('cv_matched')
                        var=1.-row['var_matched']/row['var_'+method]
                    raw=describe(direct)
                    est=describe(diff)
                    tests.append(dict(**meta,family=fam,baseline=method,**est,
                                      relative=diff.mean()/row['raw_'+method],var=var,
                                      direct=direct.mean(),direct_se=raw['se'],
                                      direct_t=raw['p_t'],direct_sign=raw['p_sign'],
                                      direct_wins=raw['wins'],direct_losses=raw['losses'],
                                      clip=clip.mean(),clip_se=clip.std(ddof=1)/np.sqrt(REPS)))
    for fam,count in (('main',64),('support',64),('reference',96)):
        h=[r for r in tests if r['family']==fam]
        assert len(h)==count
        for k in ('p_t','p_sign','direct_t','direct_sign'):holm(h,k)
        print(fam,sum(r['p_t_holm']<.05 and r['gain']>0. for r in h),
              sum(r['p_t_holm']<.05 and r['gain']<0. for r in h))
    save('gramaudit_beta_fit_means',means)
    save('gramaudit_beta_fit_tests',tests)


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
