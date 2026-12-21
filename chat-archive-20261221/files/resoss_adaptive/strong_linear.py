"""Single-real-sensor benchmarks: regularized linear Fisher summaries and offset logistic regression.
Only the physical data generator imports PyTorch. Scores and training use NumPy/SciPy.
"""
from common import *
import sensor_score as ss
import compact
import paired_stats as ps
from scipy.special import logsumexp, expit
from scipy.stats import binomtest, ttest_1samp
from functools import lru_cache

CASES_SL=(('half',.06,.5,128), ('full',.06,1.,16), ('short',.015,1.,128))
LAWS=('independent','pair','triple')
REFS=('fixed','llr','local','slope','cross','angular')
STRENGTH=np.sqrt((.28**2+.28*.96+.96**2)/3.)
_G,_W=np.polynomial.legendre.leggauss(4)
NODES=(.62+.34*_G)/STRENGTH
LW=np.log(.5*_W)

def compact_fields(z,eps,lam):
    h,W,B,V,wp,bp,dp,wi,bi,di,p,ll,I,v,lock,C,rate=compact.contractions(z,eps,lam,True)
    angles=ss.hs.harmonic(z)
    q=angles@ss.TRAP
    q=np.where(abs(q)>1.e-10,ss.hs.unit(q),angles[:,0])
    def pair(a,b,d):
        return (q*a).real,np.maximum(0.,.5*(d+(h*b).real))
    q=np.column_stack([*pair(W,B,V),*pair(wi,bi,di),*pair(wp,bp,dp),np.clip(ll,-12.,12.)])
    nuis=np.column_stack([I,v,C,rate,lock,p,np.clip(ll/6.,-6.,6.),np.log1p(V),np.log1p(di),np.log1p(dp)])
    return q,nuis

def offset_gradient(Q,tau=None):
    # Three multiplier logits and one clock-type log-odds correction.
    y,v,i,j,s,r,h=Q.T
    if tau is not None:
        a,b,c=np.exp(tau[:3])
        y,v,i,j,s,r,h=y*a,v*a,i*b,j*b,s*c,r*c,h+tau[3]
    def branch(u,w):
        t=(y+u)[:,None]*NODES
        z=LW+np.logaddexp(t,-t)-np.log(2.)-.5*(v+w)[:,None]*NODES**2
        g=logsumexp(z,axis=1)
        p=np.exp(z-g[:,None])
        du=(np.tanh(t)*p)@NODES
        dw=-.5*p@(NODES**2)
        return g,y*du+v*dw,u*du+w*dw
    a,x,b=branch(i,j)
    d,X,c=branch(s,r)
    prior=expit(h)
    posterior=expit(h+d-a)
    score=np.logaddexp(a-np.logaddexp(0.,h),d-np.logaddexp(0.,-h))
    grad=np.column_stack([(1.-posterior)*x+posterior*X,(1.-posterior)*b,posterior*c,posterior-prior])
    return score,grad

def contexts(nuis,raw):
    I=nuis[:,:2];v=nuis[:,2:4];C=nuis[:,4:6]
    rate,lock,p,ll,V,di,dp=nuis[:,6:].T
    # Deterministic, bounded scaling. The carrier and leakage variables are observable.
    a=np.column_stack([2*(I-1.),120*(v-.01),np.log(.02+C)-np.log([.09,.25]),
                       np.log(rate/.065),3*(lock-.5),2*p-1,ll,V,di,dp])
    high=np.fft.rfft(raw,axis=-1)[:,:,3:]/16.
    E=(abs(high)**2).mean(1)
    # Relative amount of energy away from known carrier frequencies.
    tail=np.column_stack([np.log(E[:,3:].mean(1)+.0001)-np.log(.01),
                          np.log((E[:,0]+.0001)/(E[:,3:].mean(1)+.0001))])
    return np.column_stack([np.ones(len(a)),np.tanh(a),np.tanh(tail)])

def interaction(D,A):
    return (D[:,:,None]*A[:,None,:]).reshape(len(A),-1)

def extract(raw,eps,lam,need=None):
    raw=np.asarray(raw,dtype=float).reshape(-1,12,16)
    z=raw@ss.sa.BASIS
    Q,nuis=compact_fields(z,eps,lam)
    fixed,D=offset_gradient(Q)
    C=contexts(nuis,raw)
    out={'fixed':fixed,'global':D,'tangent':interaction(D,C[:,:-2]),'extended':interaction(D,C),
         'compact':np.column_stack([Q,nuis])}
    if need in ('global','tangent','extended'):return out
    comp=ss.components(z,eps)
    llr,local,f=ss.projected(comp,eps,lam)
    ang=ss.project_cells(ss.reduce_cells(comp,'split'),eps,lam)
    zeta=ss.hs.harmonic(z)@ss.TRAP
    slopes=np.einsum('ntj,t->nj',abs(z)**2,ss.SLOPE)
    slope=-slopes.prod(1)
    cross=-slope*(zeta*zeta).real
    # Physical summaries without the working Gaussian increment likelihood.
    anchor,X=ss.representation(z,kind='slim')
    energy=X
    Y=np.column_stack([X,slope,cross,anchor.real,anchor.imag,anchor.real*X[:,0],
                       slopes*zeta.imag[:,None],(slopes**2)*zeta.imag[:,None]**2,
                       slopes*zeta.real[:,None]*zeta.imag[:,None],(zeta*zeta).real])
    y,v,i,j,s,r,h=Q.T
    p=expit(h)
    # Split local information over the two potential clock types.
    fields=np.column_stack([y*y-v,(1.-p)*(i*i-j),p*(s*s-r),2*y*i*(1.-p),2*y*s*p])
    a=np.column_stack([fixed,llr,local,ang.real,ang.imag,slope,cross,abs(ang)**2])
    bank=np.column_stack([a,fields,D,np.tanh(a[:,:3]),(zeta*zeta).real,slopes])
    rich=np.column_stack([bank,interaction(D,C[:,1:]),interaction(fields,C),Y])
    out.update(llr=llr,local=local,angular=ang.real,slope=slope,cross=cross,energy=energy,
               moments=Y,simple=a,bank=bank,rich=rich)
    return out

def weights(law,n):
    w,labels=ss.target(law)
    assert n%len(w)==0
    return np.tile(w,n//len(w))*(len(w)/n),np.tile(labels,n//len(w))

def norm(X,w):
    m=w@X
    s=np.sqrt(w@((X-m)**2)+1.e-16)
    return (X-m)/s,m,s

def fisher(X,w,y,rho):
    # Maximize standardized contrast, with within-class pooled covariance and ridge.
    delta=2.*((w*y)@X)
    A=X.T@(w[:,None]*X)-.25*np.outer(delta,delta)
    A.flat[::len(A)+1]+=rho
    return np.linalg.solve(A,delta)

def logistic(X,w,y,rho,offset):
    # Unpenalized intercept, regularized linear correction to a fixed prior log-odds.
    F=np.column_stack([np.ones(len(w)),X])
    beta=np.zeros(F.shape[1])
    penalty=np.full(len(beta),rho)
    penalty[0]=0.
    def objective(b):
        return w@np.logaddexp(0.,-y*(offset+F@b))+.5*(penalty*b)@b
    for _ in range(32):
        p=expit(-y*(offset+F@beta))
        g=((-w*y*p)@F)+penalty*beta
        if abs(g).max()<1.e-9:break
        A=F.T@((p*(1-p)*w)[:,None]*F)
        A.flat[::len(A)+1]+=penalty
        v=np.linalg.solve(A,g)
        step=1.
        base=objective(beta)
        while step>1.e-8 and objective(beta-step*v)>base-1.e-4*step*(v@g):
            step*=.5
        beta-=step*v
    assert abs(g).max()<2.e-7
    return beta

def single_model(data,law,kind,rho,method):
    a=data[kind]
    w,y=weights(law,len(a))
    X,m,s=norm(a,w)
    intercept=0.
    add=method=='offset'
    if method=='fisher':b=fisher(X,w,y,rho)
    elif method in ('logit','offset'):
        t=logistic(X,w,y,rho,data['fixed'] if add else 0.)
        intercept=t[0];b=t[1:]
    else:raise ValueError(method)
    coef=b/s
    return (kind,coef,intercept-m@coef,add)

def apply(data,model):
    kind,coef,intercept,add=model
    return data[kind]@coef+intercept+(data['fixed'] if add else 0.)

def variants(dev):
    if dev:
        for kind in ('global','tangent','extended','bank','rich'):
            for rho in (.01,.05,.2,.8):
                yield f'{kind}_offset{rho}',kind,rho,'offset'
        for kind in ('simple','moments','bank','rich'):
            for rho in (.01,.1,.5):
                yield f'{kind}_fisher{rho}',kind,rho,'fisher'
    else:
        yield from FROZEN

def fitmany(seed,eps,lam,law,dev):
    raw=ss.generate(seed,eps,lam,law)
    assert raw.shape[0]*raw.shape[1]==6144
    data=extract(raw,eps,lam)
    return {key:single_model(data,law,k,r,m) for key,k,r,m in variants(dev)}

def physics(N,seed,eps,lam,on):
    import sensor_physics as sp
    sp.torch.set_num_threads(1)
    z=sp.draw(N,seed,eps,lam,'cpu',on=on)
    return z['raw']

def validate():
    import sensor_network as sn
    raw=physics(512,860010000,.06,1.,False)
    z=raw@ss.sa.BASIS
    Q,nuis=compact_fields(z,.06,1.)
    L,D=offset_gradient(Q)
    checks=dict(input=abs(np.column_stack([Q,nuis])-sn.variables(z,.06,1.)).max(),
                fixed=abs(L-sn.fixed(sn.variables(z,.06,1.))).max())
    err=[]
    for d in np.eye(4)*1.e-5:
        ref=(offset_gradient(Q,d)[0]-offset_gradient(Q,-d)[0])/2.e-5
        err.append(abs(ref-D@(d/1.e-5)).max())
    checks['tangent']=max(err)
    r=ss.stats(z,.06,1.)[0]
    a=extract(raw,.06,1.)
    checks['references']=max(abs(r[key]-a[key]).max() for key in r if key!='lock')
    w,y=weights('triple',510)
    X=norm(a['moments'][:510],w)[0]
    beta=fisher(X,w,y,.1)
    x1=X[y>0];x0=X[y<0]
    delta=x1.mean(0)-x0.mean(0)
    S=(np.cov(x1,rowvar=False,bias=True)+np.cov(x0,rowvar=False,bias=True))/2.
    checks['fisher']=abs((S+.1*np.eye(len(beta)))@beta-delta).max()
    assert max(checks.values())<1.e-7
    print(checks,flush=True)
    record('strong_linear_check',checks)

def develop():
    validate()
    rows=[]
    for i,(case,eps,lam,n) in enumerate(CASES_SL):
        data=[]
        for split in (0,1):
            raw=physics(16384,860100000+300000*i+20000*split,eps,lam,split)
            data.append(extract(raw,eps,lam))
        for j in range(3):
            for law in LAWS:
                models=fitmany(861100000+200000*i+30000*j,eps,lam,law,True)
                for key in list(REFS)+list(models):
                    u,v=[a[key] if key in REFS else apply(a,models[key]) for a in data]
                    stat=(v.mean()-u.mean())*np.sqrt(n)/u.std()
                    rows.append(dict(case=case,rep=j,law=law,key=key,shift=stat))
        print(case,'done',flush=True)
    save('strong_linear_dev',rows)

FROZEN=(('moments','moments',.1,'fisher'),
        ('simple','simple',.5,'fisher'),
        ('rich','rich',.5,'fisher'),
        ('tangent','tangent',.8,'offset'),
        ('global','global',.2,'offset'),
        ('extended','extended',.2,'offset'),
        ('banked','rich',.2,'offset'))
M=2048
BLOCK=4096
REPS=8
K=int(np.floor((M+1)*.05))

def fit(raw,eps,lam,law='triple',key='tangent'):
    """Provide training data as sensor_score.generate output, or flatten complete branch groups."""
    k,r,m={q:(a,b,c) for q,a,b,c in FROZEN}[key]
    data=extract(raw,eps,lam,need=k)
    return single_model(data,law,k,r,m)

def predict(raw,eps,lam,model):
    """One score per raw history. Sum over a group and calibrate on independent null groups."""
    return apply(extract(raw,eps,lam,need=model[0]),model)

def save_models(path,models):
    q={}
    for key,(kind,coef,intercept,add) in models.items():
        q[key+'_kind']=kind
        q[key+'_coef']=coef
        q[key+'_intercept']=intercept
        q[key+'_add']=add
    np.savez_compressed(path,keys=list(models),**q)

def load_models(path):
    with np.load(path,allow_pickle=False) as obj:
        return {str(key):(str(obj[key+'_kind']),obj[key+'_coef'],float(obj[key+'_intercept']),
                          bool(obj[key+'_add'])) for key in obj['keys']}

def train_case(i):
    case,eps,lam,n=CASES_SL[i]
    path=ROOT/f'strong_linear_{case}_models.npz'
    models={}
    for j in range(REPS):
        for law in LAWS:
            seed=855000000+1000000*i+30000*j
            f=fitmany(seed,eps,lam,law,False)
            models.update({f'{k}_{law}_{j}':v for k,v in f.items()})
        print('train',case,j,flush=True)
    save_models(path,models)
    f=load_models(path)
    for k in f:
        assert np.array_equal(f[k][1],models[k][1]) and f[k][2:]==models[k][2:]
    return f

def test_case(i,train=True):
    import scalar_fit as sf
    sf.torch.set_num_threads(1)
    case,eps,lam,n=CASES_SL[i]
    assert M*n%BLOCK==0 and BLOCK%n==0
    models=train_case(i) if train else load_models(ROOT/f'strong_linear_{case}_models.npz')
    ratio={f'ratio_triple_{j}':sf.restore(sf.path(case,j,'triple'),'cpu')[0]['ratio']
           for j in range(REPS)}
    keys=[*REFS,*models,*ratio]
    assert len(keys)==len(set(keys))
    # Preassemble linear maps, avoiding redundant matrix products.
    by_kind={}
    for j,key in enumerate(keys):
        if key in models:by_kind.setdefault(models[key][0],[]).append(j)
    colmap={}
    for kind,cols in by_kind.items():
        q=[models[keys[j]] for j in cols]
        colmap[kind]=(cols,np.column_stack([r[1] for r in q]),np.array([r[2] for r in q]),
                       np.array([float(r[3]) for r in q]))
    scores=[];aucs=[];start=time.perf_counter()
    for b in range(M*n//BLOCK):
        views=[]
        for split in range(3):
            seed=862000000+2000000*i+500000*split+1000*b
            raw=physics(BLOCK,seed,eps,lam,bool(split==2))
            data=extract(raw,eps,lam)
            val=np.empty((BLOCK,len(keys)))
            val[:,:len(REFS)]=np.column_stack([data[key] for key in REFS])
            for kind,(cols,coef,inter,add) in colmap.items():
                val[:,cols]=data[kind]@coef+inter+data['fixed'][:,None]*add
            for key,model in ratio.items():
                val[:,keys.index(key)]=sf.predict(data['compact'],model)
            if b==0 and split==0:
                for key,model in models.items():
                    assert abs(apply(data,model)-val[:,keys.index(key)]).max()<1.e-9
                ref=sf.inputs(raw,eps,lam)['ratio']
                assert np.array_equal(ref,data['compact'])
                ref=predict(raw[:128],eps,lam,models['tangent_triple_0'])
                assert abs(val[:128,keys.index('tangent_triple_0')]-ref).max()<1.e-9
            assert np.isfinite(val).all()
            views.append(val)
        scores.append(np.stack([v.reshape(-1,n,len(keys)).sum(1) for v in views]))
        # Compute block AUROCs in one sort per column, with exact half credit for ties.
        from scipy.stats import rankdata
        ranks=rankdata(np.vstack(views[1:]),axis=0,method='average')
        aucs.append((ranks[BLOCK:].mean(0)-.5*(BLOCK+1))/BLOCK)
        if (b+1)%8==0 or b==0:print('test',case,b+1,round(time.perf_counter()-start,2),flush=True)
    scores=np.concatenate(scores,axis=1)
    assert scores.shape==(3,M,len(keys))
    np.savez_compressed(ROOT/f'strong_linear_{case}_holdout.npz',keys=keys,group=scores,auc=aucs)

def summary():
    from calibrated_test import wilson,difference
    summary=[];fixed=[];trials=[];contrasts=[]
    for case,eps,lam,n in CASES_SL:
        with np.load(ROOT/f'strong_linear_{case}_holdout.npz',allow_pickle=False) as d:
            keys=list(d['keys'])
            cal,neg,pos=d['group']
            auc=d['auc'].mean(0)
        thresholds=np.sort(cal,axis=0)[-K]
        reject0=neg>thresholds;reject1=pos>thresholds
        for i,key in enumerate(keys):
            f,f1,f2=wilson(reject0[:,i]);p,l,h=wilson(reject1[:,i])
            trials.append(dict(case=case,n=n,key=key,k=K,groups=M,threshold=thresholds[i],
                               false_positive=f,lo0=f1,hi0=f2,power=p,lo1=l,hi1=h,auc=auc[i]))
        for other in ('fixed','llr','local','ratio_triple_0'):
            key='tangent_triple_0'
            stat=difference(reject1[:,keys.index(key)],reject1[:,keys.index(other)])
            fixed.append(dict(case=case,key=key,other=other,**stat,primary=1,holm=''))
        results={}
        sets=[f'{k}_{law}' for k,_,_,_ in FROZEN for law in LAWS]+['ratio_triple']
        for key in sets:
            ids=[keys.index(f'{key}_{j}') for j in range(REPS)]
            v=reject1[:,ids].mean(0)
            results[key]=v
            p,l,h=ci(v)
            summary.append(dict(case=case,n=n,key=key,mean=p,low=l,high=h,
                                false_positive=reject0[:,ids].mean(),auc=auc[ids].mean(),
                                reps=REPS,groups=M))
        for key in ('tangent','moments'):
            for other in ('independent','pair'):
                d=results[key+'_triple']-results[key+'_'+other]
                p,l,h=ci(d)
                val=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(p)<1.e-14)
                contrasts.append(dict(case=case,key=key+'_triple',other=key+'_'+other,
                                  delta=p,low=l,high=h,wins=(d>0).sum(),p=val,primary=1,holm=''))
        print(case,[(x['key'],round(float(x['mean']),3)) for x in summary
              if x['case']==case and x['key'].endswith('triple')],flush=True)
    assert ps.adjust(fixed)==12 and ps.adjust(contrasts)==12
    save('strong_linear_results',trials);save('strong_linear_avgs',summary)
    save('strong_linear_frozen',fixed);save('strong_linear_sampling',contrasts)

def sensitivity():
    """Additional, explicitly post hoc risk checks for the frozen finite family."""
    from scipy.stats import binom
    tasks=3*(len(REFS)+REPS*len(FROZEN)*len(LAWS)+REPS)
    safe=int(binom.ppf(.05/tasks,M,.05))
    bound=tasks*binom.cdf(safe-1,M,.05)
    assert bound<=.05<tasks*binom.cdf(safe,M,.05)
    rows=[]
    for case,eps,lam,n in CASES_SL:
        with np.load(ROOT/f'strong_linear_{case}_holdout.npz',allow_pickle=False) as d:
            keys=d['keys'].tolist()
            cal,u,v=d['group']
        # Exactly floor(alpha M) strict negatives above the empirical cut if no ties.
        for rule,k,ref in (('joint',safe,cal),('empirical_roc',int(.05*M)+1,u)):
            threshold=np.sort(ref,axis=0)[-k]
            rate=(u>threshold).mean(0)
            power=(v>threshold).mean(0)
            if rule=='empirical_roc':assert np.all(rate==int(.05*M)/M)
            for j,key in enumerate(keys):
                rows.append(dict(case=case,n=n,key=key,rule=rule,k=k,threshold=threshold[j],
                                 false_positive=rate[j],power=power[j]))
    assert len(rows)==2*tasks
    save('strong_linear_sensitivity',rows)
    record('strong_linear_sensitivity',dict(tasks=tasks,groups=M,k=safe,failure=bound,
               observed_max=max(r['false_positive'] for r in rows if r['rule']=='joint'),
               roc_rate=int(.05*M)/M))
    print(tasks,safe,bound)
    for case,*_ in CASES_SL:
        for rule in ('joint','empirical_roc'):
            print(case,rule)
            for k in ('moments_independent','moments_pair','moments_triple','tangent_triple','ratio_triple','fixed','llr'):
                sub=[r for r in rows if r['rule']==rule and r['case']==case
                      and (r['key']==k or r['key'].startswith(k+'_'))]
                print(k,*[round(np.mean([r[f] for r in sub])*100,2) for f in ('power','false_positive')])

def diagnostic():
    """Supplement: known sign decomposition for a fixed, independent scalar statistic."""
    rows=[]
    for i,(case,eps,lam,n) in enumerate(CASES_SL):
        models=load_models(ROOT/f'strong_linear_{case}_models.npz')
        scores=[]
        for j in range(8):
            raw=ss.generate(858000000+i*300000+j*30000,eps,lam,'triple')
            data=extract(raw,eps,lam)
            d={q:data[q] for q in REFS}
            for tag in ('moments','tangent','simple','rich'):
                d[tag]=apply(data,models[tag+'_triple_0'])
            scores.append(np.column_stack(list(d.values())).reshape(-1,3,len(d)))
        a,b,z=np.concatenate(scores).transpose(1,0,2)
        e=.5*(a+b)-z
        o=.5*(a-b)
        var_e=e.var(0,ddof=1)
        odd2=(o*o).mean(0)
        v0=z.var(0,ddof=1)
        vp=(.5*(a+b)).var(0,ddof=1)+odd2
        vi=(v0+vp)/3072.
        va=(var_e+odd2)/3072.
        vt=var_e/2048.
        # Averaging conditional iid sign flips exactly reproduces the variance sum.
        assert np.all(var_e>0.) and np.allclose((vt<va),odd2>.5*var_e)
        for c,key in enumerate(d):
            rows.append(dict(case=case,key=key,sources=len(a),mean=e[:,c].mean(),even_var=var_e[c],
                         odd_mse=odd2[c],independent_var=vi[c],pair_var=va[c],triple_var=vt[c],
                         t_over_i=vt[c]/vi[c],t_over_p=vt[c]/va[c],odd_over_even=odd2[c]/var_e[c]))
        print(case,'diagnostic',flush=True)
    save('strong_linear_diagnostic',rows)

def audit():
    """Rebuild decision ranks with searchsorted, tests with a binomial CDF and a subset of scores."""
    from scipy.stats import binom
    records=table('strong_linear_results')
    largest=0.;sample=0.;njoined=0
    trained=set();test=set()
    rows=table('strong_linear_frozen')
    assert len(rows)==12
    for i,(case,eps,lam,n) in enumerate(CASES_SL):
        for j in range(REPS):
            s=855000000+1000000*i+30000*j
            trained.update(s+3000*b+100*a+r for b in range(2)
                           for a in range(6) for r in (0,1,2,8,9))
        for split in range(3):
            for b in range(M*n//BLOCK):
                seed=862000000+2000000*i+500000*split+1000*b
                for r in (0,1,2,8,9):
                    assert seed+r not in test
                    test.add(seed+r)
        models=load_models(ROOT/f'strong_linear_{case}_models.npz')
        with np.load(ROOT/f'strong_linear_{case}_holdout.npz',allow_pickle=False) as d:
            keys=d['keys'].tolist()
            cal,u,v=d['group']
            auc=d['auc']
        assert cal.shape==u.shape==v.shape==(M,len(keys))
        assert auc.shape==(M*n//BLOCK,len(keys))
        assert np.isfinite([cal,u,v]).all() and (auc>=0.).all() and (auc<=1.).all()
        pos={}
        for j,key in enumerate(keys):
            row,=[r for r in records if r['case']==case and r['key']==key]
            scores=np.sort(cal[:,j])
            neg=M-np.searchsorted(scores,u[:,j],side='left')<K
            pos[key]=M-np.searchsorted(scores,v[:,j],side='left')<K
            for col,val in [('power',pos[key].mean()),('false_positive',neg.mean()),
                            ('auc',auc[:,j].mean()),('threshold',scores[-K])]:
                largest=max(largest,abs(float(row[col])-val))
            njoined+=1
        for row in rows:
            if row['case']!=case:continue
            a,b=pos[row['key']],pos[row['other']]
            left=np.count_nonzero(a&~b);right=np.count_nonzero(b&~a)
            assert (left,right)==(int(row['n10']),int(row['n01']))
            p=min(1.,2.*binom.cdf(min(left,right),left+right,.5))
            largest=max(largest,abs(p-float(row['p'])))
        # Refit the main candidate and regenerate the first held-out calibration block only.
        data=ss.generate(855000000+1000000*i,eps,lam,'triple')
        m=fit(data,eps,lam)
        trained_m=models['tangent_triple_0']
        sample=max(sample,abs(m[1]-trained_m[1]).max(),abs(m[2]-trained_m[2]))
        raw=physics(BLOCK,862000000+2000000*i,eps,lam,False)
        z=extract(raw,eps,lam)
        for key in ('tangent_triple_0','moments_pair_0','rich_independent_0','fixed','local','llr'):
            score=apply(z,models[key]) if key in models else z[key]
            sample=max(sample,abs(score.reshape(-1,n).sum(1)-cal[:BLOCK//n,keys.index(key)]).max())
    assert not (test & trained)
    for tab in (rows,table('strong_linear_sampling')):
        assert len(tab)==12
        seq=sorted(tab,key=lambda r:float(r['p']))
        values=np.minimum(1.,np.maximum.accumulate(np.array([float(r['p']) for r in seq])*np.arange(12,0,-1)))
        largest=max(largest,abs(values-[float(r['holm']) for r in seq]).max())
    assert njoined==len(records)==3*(len(REFS)+len(FROZEN)*len(LAWS)*REPS+REPS)
    assert largest<1.e-10 and sample<1.e-8
    checks=dict(rows=njoined,stat_error=largest,refit_and_score_error=sample,
                seeds_fit=len(trained),seeds_test=len(test),collisions=0)
    record('strong_linear_audit',checks)
    print(checks)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['dev','verify','confirm','summary','test','audit','diagnostic','sensitivity'])
    parser.add_argument('--case',choices=[c[0] for c in CASES_SL])
    a=parser.parse_args()
    if a.action=='dev':develop()
    elif a.action=='verify':validate()
    elif a.action=='summary':summary()
    elif a.action=='audit':audit()
    elif a.action=='diagnostic':diagnostic()
    elif a.action=='sensitivity':sensitivity()
    else:
        for i,(case,_,_,_) in enumerate(CASES_SL):
            if a.case is None or a.case==case:test_case(i,a.action=='confirm')
        if a.case is None:summary()
