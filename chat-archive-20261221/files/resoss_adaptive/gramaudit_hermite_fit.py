"""Independent skew- and symmetric-prior comparison for triplet controls."""
from common import np,save,table,time,sys
from scipy.linalg import cho_factor,cho_solve
from gramaudit_sigma_fit import init,FEATS,student
from gramaudit_beta_fit import gram,select
from gramaudit_beta_data import (BS,TRAIN,TEST,REPS,working,physical,rule,REF)
from gramaudit_sigma_check import statics
from gramaudit_sigma_results import describe,holm
from gramaudit_orbit import four
from gramaudit_orbit_beta import beta_chart,normalized
from gramaudit_hermite import first_pair,beta_moments,corrected
from gramaudit_hermite_fast import hermite4,standard
from period_core import draws
from gram_sensor import gaussian
from slowpair import mix,proxy,AMP
from slowpair_netgrid import digital


PRIORS=((1.,1.),(2.,5.),(.7,1.8))
CASES=tuple((a,c,K,m,la)for a,c in PRIORS for K in (12,48)for m in (1,3)for la in (.03,1.,8.64))
METHODS=('raw','binary','matched','H1','H4','dense')
BASE=3180140000
PILOT=3180983000
DENSE=24


def sample(case,W,n,seed,train=True,verify=False):
    a,c,K,m,la=case
    b=la/np.sqrt(K)
    mu,M=beta_moments(a,c,6)
    d=draws(n,K,m,seed)
    anchor=2.*np.random.default_rng(seed+1).beta(a,c,n)-1.
    t,p=first_pair(anchor,a,c)
    if a==c==1.:
        x,w=four(anchor)
    else:
        tp,pp,x,w=beta_chart(anchor,a,c)
        assert max(np.max(abs(tp-t)),np.max(abs(pp-p)))<1.e-11
    y=physical(d,t,m,la)
    flat=y.reshape(2*n,K,2)
    prior=working(flat,m,la,a,c).reshape(n,2)
    feat=student(flat,m,la,W)[0].reshape(n,2,-1)
    raw=np.sum(feat*((prior-t)*p/b)[:,:,None],axis=1)
    data=dict(t=t,prob=p,prior=prior,f=feat,raw=raw)
    if not train or verify:
        data['large']=working(flat,m,la,a,c,full=True).reshape(n,2)
    z=gaussian(d,m,la)[2]
    x0,latent=statics(d)
    px=np.stack([proxy(x0,z,u,m,la)[0]for u in t.T],axis=1)
    f=student(px.reshape(2*n,K,2),m,la,W)[0].reshape(n,2,-1)
    obs,sp,trend,_,rad,R=mix.frame(z,m,la/K,x=x0)
    grid=digital(latent[:,:2],d[5],latent[:,3],6)
    e=mix.evidence(obs,sp,trend,R,rad,d[6]**2,grid)
    def cv(z):
        return raw-np.sum(f*((z-(t-mu)/b)*p)[:,:,None],axis=1)
    matched=standard(e,t,x,w,mu,b,AMP)
    data['matched']=cv(matched)
    diag={}
    if train:
        def ref(order):
            nodes,prob=rule(a,c,order)
            return normalized(e,t,np.broadcast_to(nodes,(n,order)),
                              np.broadcast_to(prob,(n,order)),AMP*b,mu)/b
        dense=ref(DENSE)
        val,extra=corrected(e,t,p,mu,M,b,AMP,(1,4),check=True)
        H=hermite4(e,t,p,mu,M,b,AMP)
        labels=dict(matched=matched,binary=val[0],H1=val[1],H4=H,dense=dense)
        for method,s in labels.items():
            data[method]=cv(s)
            diag['err_'+method]=np.sum(p*(s-dense)**2)/n
            diag['out_'+method]=np.sum(p*(abs(mu+b*s)>1.))/n
            diag['max_'+method]=np.max(abs(mu+b*s))
        diag['fast']=np.max(abs(H-val[4]))
        diag['floor']=np.sum(p*(extra[4]<1.))/n
        assert diag['fast']<1.e-8*(1.+np.max(abs(H))),diag
        if verify:
            d48=ref(48)
            d96=ref(96)
            u=normalized(e,t,x,w,AMP*b,mu)/b
            v=normalized(e,t,t,p,AMP*b,mu)/b
            diag['matched_diff']=np.max(abs(u-matched))
            diag['binary_diff']=np.max(abs(v-val[0]))
            diag['dense24']=np.max(abs(dense-d48))
            diag['dense48']=np.max(abs(d48-d96))
            full=working(flat,m,la,a,c,n=48,full=True).reshape(n,2)
            diag['large24']=np.max(abs(data['large']-full))
            diag['prior24']=np.max(abs(prior-working(flat,m,la,a,c,n=48).reshape(n,2)))
    return data,diag


def assemble(case,W,seed,train):
    start=0 if train else 20
    n=TRAIN if train else TEST
    chunks=[sample(case,W,BS,seed+start+5*j,train)for j in range(n//BS)]
    table={k:np.concatenate([d[k]for d,_ in chunks])for k in chunks[0][0]}
    diag={}
    for k in chunks[0][1]:
        vals=[g[k]for _,g in chunks]
        diag[k]=max(vals)if k.startswith('max')or k=='fast'else np.mean(vals)
    return table,diag


def solve(train,test,b):
    M=gram(train['f'],train['prob'])
    G=gram(test['f'],test['prob'])
    ridge=max(.1*np.trace(M)/len(M),1.e-12)
    R=1.1*M+ridge*np.eye(len(M))
    C=cho_factor(R)
    q=test['matched'].mean(0)
    q0=test['raw'].mean(0)
    prev=test['prior']
    y=test['t']
    prob=test['prob']
    loss=lambda z:np.sum(prob*(z-y)**2)/len(y)
    prior=loss(prev)
    row=dict(ridge=ridge,raw_prior=prior,raw_large=loss(test['large']),
             clip_prior=loss(prev.clip(-1.,1.)),clip_large=loss(test['large'].clip(-1.,1.)))
    for method in METHODS:
        vector=train[method]
        rhs=vector.mean(0)
        v=-cho_solve(C,rhs)
        reg=b**2*(v@G@v)
        est=prior+reg+2.*b*b*q@v
        check=prior+reg+2.*b*b*q0@v
        pred=prev+b*(test['f']@v)
        raw=loss(pred)
        assert abs(check-raw)<5.e-10*(1.+raw)
        assert np.max(abs(R@v+rhs))<1.e-8*(1.+np.max(abs(rhs)))
        row['raw_'+method]=raw
        row['clip_'+method]=loss(pred.clip(-1.,1.))
        row['cv_'+method]=est
        row['var_'+method]=np.var(vector,axis=0,ddof=1).sum()
        row['outside_'+method]=np.sum(prob*(abs(pred)>1.))/len(y)
    assert all(np.isfinite(v)for v in row.values())
    return row


def one(i,j,pilot=False):
    a,c,K,m,la=CASES[i]
    key=PILOT+200*i if pilot else BASE+3600*i+110*j
    W=init(key+100)
    train,diag=assemble(CASES[i],W,key,True)
    test,_=assemble(CASES[i],W,key,False)
    rows=[]
    for name,ix in FEATS.items():
        data=solve(select(train,ix),select(test,ix),la/np.sqrt(K))
        rows.append(dict(i=i,rep=j,seed=key,feature=name,a=a,c=c,K=K,m=m,la=la,
                         n=TRAIN,test=TEST,**diag,**data))
    return rows


def run(worker):
    pilot=worker=='pilot'
    tic=time.perf_counter()
    rows=[]
    for i in range(len(CASES)):
        if pilot and i not in (0,5,11,13,17,22,26,28,35):continue
        if not pilot and i%2!=int(worker):continue
        for j in range(1 if pilot else REPS):
            rows+=one(i,j,pilot)
            if pilot or j%8==7:
                save('gramaudit_hermite_fit_'+worker,rows)
                print(i,j,round(time.perf_counter()-tic,1),flush=True)


def check():
    rows=[]
    for i,case in enumerate(CASES):
        a,c,K,m,la=case
        seed=PILOT+200*i+30
        W=init(seed+100)
        _,diag=sample(case,W,32,seed,True,True)
        rows.append(dict(i=i,a=a,c=c,K=K,m=m,la=la,seed=seed,n=32,**diag))
    save('gramaudit_hermite_fit_check',rows)
    print({k:max(x[k]for x in rows)for k in diag if k.endswith(('diff','24','48','fast'))},flush=True)


def summary():
    data=table('gramaudit_hermite_fit_0')+table('gramaudit_hermite_fit_1')
    assert len(data)==len(CASES)*REPS*len(FEATS)
    seen=set()
    for i in range(len(CASES)):
        for j in range(REPS):
            seed=BASE+3600*i+110*j
            keys={seed+start+5*k+h for start,z in ((0,TRAIN),(20,TEST))
                  for k in range(z//BS)for h in range(2)}
            keys.add(seed+100)
            assert not seen&keys and max(keys)<3180280000
            seen|=keys
    means=[]
    tests=[]
    target={'err':('matched','binary','H1'),
            'var':('matched','binary','H1','raw','dense'),
            'risk':('matched','binary','H1','raw','dense','prior','large')}
    for i,(a,c,K,m,la)in enumerate(CASES):
        for feat in FEATS:
            v=[r for r in data if int(r['i'])==i and r['feature']==feat]
            assert sorted(int(r['rep'])for r in v)==list(range(REPS))
            assert all(int(r['seed'])==BASE+3600*i+110*int(r['rep'])for r in v)
            col=lambda k:np.array([float(r[k])for r in v])
            meta=dict(i=i,a=a,c=c,K=K,m=m,la=la,feature=feat,reps=REPS,n=TRAIN,test=TEST)
            row=dict(meta)
            for k in list(v[0])[list(v[0]).index('err_matched'):]:
                q=col(k)
                row[k]=q.mean()
                row[k+'_se']=q.std(ddof=1)/np.sqrt(REPS)
            means.append(row)
            for metric,methods in target.items():
                if metric=='err'and feat!='channels':continue
                for method in methods:
                    if metric=='risk':
                        direct=col('raw_'+method)-col('raw_H4')
                        clip=col('clip_'+method)-col('clip_H4')
                        diff=direct if method in REF else col('cv_'+method)-col('cv_H4')
                        den=row['raw_'+method]
                    else:
                        den=row[metric+'_'+method]
                        diff=col(metric+'_'+method)-col(metric+'_H4')
                        direct=clip=diff
                    fam='main'if method=='matched'else 'other'
                    est=describe(diff)
                    raw=describe(direct)
                    tests.append(dict(**meta,family=fam,metric=metric,baseline=method,
                                      **est,relative=diff.mean()/den,
                                      direct=direct.mean(),direct_se=raw['se'],
                                      direct_t=raw['p_t'],direct_sign=raw['p_sign'],
                                      direct_wins=raw['wins'],direct_losses=raw['losses'],
                                      clip=clip.mean(),clip_se=clip.std(ddof=1)/np.sqrt(REPS)))
    for fam in ('main','other'):
        for metric,base in target.items():
            h=[r for r in tests if r['family']==fam and r['metric']==metric]
            count=(36 if metric=='err' else 72)*(1 if fam=='main'else len(base)-1)
            assert len(h)==count,(len(h),count)
            for k in ('p_t','p_sign','direct_t','direct_sign'):holm(h,k)
            print(fam,metric,len(h),sum(r['p_t_holm']<.05 and r['gain']>0. for r in h),
                  sum(r['p_t_holm']<.05 and r['gain']<0. for r in h))
    save('gramaudit_hermite_fit_means',means)
    save('gramaudit_hermite_fit_tests',tests)


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='summary':summary()
    else:run(sys.argv[1])
