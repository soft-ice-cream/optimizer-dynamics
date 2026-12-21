"""Unlabeled identifiability of the coupling from histories, no query or future in this file."""
from common import *
from systems import params,high,H,noise,init
from cost_adapt import fast
from scipy.stats import rankdata
CLOCK=np.arange(12)-5.5
SLOPE=CLOCK/(CLOCK@CLOCK)
A=("exchange","endpoint","energy_var","curvature","phase_rotation","odd_cue","odd_force")
def make_group(n,seed,stress,on,eps=.06):
    p=params(n,seed,stress)
    k=np.random.default_rng(seed+8).uniform(.28,.96,n)
    sign=np.random.default_rng(seed+9).choice([-1.,1.],n)
    p['nonlinear'][:]=on
    p['kappa']=k*sign*on
    x=high(p,seed+1,eps,H,False)[0]+noise(p,seed+2,12)
    return x,sign
def statistics(x,sign):
    a,b=x.transpose(2,0,1)
    i=abs(a)**2;j=abs(b)**2
    u=i@SLOPE;v=j@SLOPE
    energy=-u*v
    endpoints=-(i[:,-1]-i[:,0])*(j[:,-1]-j[:,0])/121.
    amp=u*u+v*v
    curv=-(b[:,0].conj()*(b[:,11]-2*b[:,6]+b[:,1])).real/25.
    phase=(a[:,:-1].conj()**2*np.diff(b)).imag
    # t+1 : t+2 disjoint from the phase observation at t
    force=-(a[:,:-2].conj()**2*b[:,:-2]).imag*np.diff(i[:,1:])
    return np.column_stack([energy,endpoints,amp,curv,phase.mean(1)**2,
         sign*phase.mean(1),sign*(force.mean(1))])
def null_efficiency():
    x=SLOPE;v=np.zeros(12);v[0],v[-1]=-1/11.,1/11.
    A=np.outer(x,x)
    rng=np.random.default_rng(45000000)
    ratios=[]
    for j in range(100):
        B=rng.normal(size=(12,12))
        B=B-B.mean(0,keepdims=True)-B.mean(1,keepdims=True)+B.mean()
        B/=CLOCK@B@CLOCK
        ratios.append((B*B).sum()/(A*A).sum())
    ratio=(v@v/(x@x))**2
    assert min(ratios)>=1-1e-10
    assert abs(ratio-(2*143/121)**2)<1e-12
    return dict(sum_t2=CLOCK@CLOCK,endpoint_to_slope=ratio,min_random_ratio=min(ratios))
def coefficients():
    K=(.28+.96)/2
    K2=(.28**2+.28*.96+.96**2)/3
    I=1.15;I2=(.45**2+.45*1.85+1.85**2)/3
    return np.array([K2*I2*I/2,K2*I2*I/2,5*K2*I2*I/8,K2*I*I/2,np.nan,K*I2/(2*np.sqrt(2)),K*I2*I/np.sqrt(2)])
def validate_coeff():
    # Fixed amplitude law, centered sign antithetics, no measurement noise required for the
    # exact conditional expectations of exchange, endpoint, curvature and the two odd probes.
    report=[];expected=coefficients()
    for eps in (.0001,.0005,.003,.01,.03,.06):
        terms=[]
        for i in range(32):
            n=512;seed=45010000+i*100
            p=params(n,seed,False)
            k=np.random.default_rng(seed+8).uniform(.28,.96,n)
            obs=[]
            for s in [1.,-1.,0.]:
                p['nonlinear'][:]=s!=0
                p['kappa']=s*k
                x=high(p,seed+1,eps,H,False)[0]
                obs.append(statistics(x,np.full(n,s)))
            y=(.5*(obs[0]+obs[1])-obs[2])/eps**2
            y[:,5:]*=eps
            terms.append(y.mean(0))
        for j,name in enumerate(A):
            if j in (2,4):continue
            v=np.array(terms)[:,j]
            report.append(dict(eps=eps,feature=name,theory=expected[j],estimate=v.mean(),
                ratio=v.mean()/expected[j],se=v.std(ddof=1)/np.sqrt(len(v))))
        print('scaling',eps,[round(x['ratio'],3) for x in report[-5:]],flush=True)
    save('unlabeled_scale',report)
    assert all(abs(x['estimate']-x['theory'])<5*x['se']+.01 for x in report if x['eps']==.0001)
def stack_features(x,s):
    v=statistics(x,s)
    feats=fast(x)
    a,b=x.transpose(2,0,1)
    raw=np.column_stack([a.real,a.imag,b.real,b.imag])
    return dict(stats=v,raw=raw,angles=feats,
       fused=np.column_stack([feats,v[:,:5],abs(a)**2,abs(b)**2]))
def bank(tag,on,test):
    n=65536 if test else 16384
    base=(48000000 if test else 46000000)+int(tag=='stress')*500000+int(on)*100000
    z=[]
    for i in range(n//512):
        x,s=make_group(512,base+100*i,tag=='stress',on)
        z.append(stack_features(x,s))
    return {k:np.concatenate([w[k] for w in z]) for k in z[0]}
def train_rules(p,q):
    from sklearn.ensemble import HistGradientBoostingClassifier
    models={}
    n=len(p['stats'])
    for k in ('raw','angles','fused'):
        x=np.concatenate([p[k],q[k]])
        y=np.repeat([0,1],n)
        # Calibrate on an independent part of the simulator stream.
        mask=np.tile(np.arange(n)<12288,2)
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,
           l2_regularization=1.,random_state=173,early_stopping=False)
        model.fit(x[mask],y[mask])
        models[k]=model
    return models
def output(z,models):
    scores={k:z['stats'][:,i] for i,k in enumerate(A)}
    for k,v in models.items():scores['boost_'+k]=v.predict_proba(z[k])[:,1]
    return scores
def fit_rules(d):
    p,q=d
    models=train_rules(p,q)
    stats=[output(z,models) for z in d]
    turns={}
    for k in stats[0]:
        sl=slice(12288,None) if k.startswith('boost_') else slice(None)
        x=stats[0][k][sl];y=stats[1][k][sl]
        turns[k]=(x.mean(),y.mean())
    return models,turns
def auc(x,y):
    n=len(x);m=len(y)
    return (rankdata(np.r_[x,y])[n:].sum()-m*(m+1)/2)/(n*m)
SIZES=(1,4,16,64,256,1024)
def evaluate():
    stats=[];group=[];mc=[]
    learned={}
    for tag in ('std','stress'):
        fit_data=[bank(tag,q,False) for q in (False,True)]
        learned[tag]=fit_rules(fit_data)
        print('trained',tag,flush=True)
        tests=[bank(tag,q,True) for q in (False,True)]
        for origin in (['std'] if tag=='std' else ['std','stress']):
            clf,params_=learned[origin]
            w=[output(z,clf) for z in tests]
            for k in w[0]:
                x,y=w[0][k],w[1][k]
                a,b=params_[k]
                h0,h1=(x-a)/(b-a),(y-a)/(b-a)
                stats.append(dict(test=tag,cal=origin,method=k,mean0=x.mean(),mean1=y.mean(),sd0=x.std(ddof=1),
                    sd1=y.std(ddof=1),cal0=a,cal1=b,ratio=(y.mean()-x.mean())/np.sqrt((x.var()+y.var())*.5),
                    auc=auc(h0,h1),adapt0=h0.mean(),adapt1=h1.mean()))
                for m in SIZES:
                    u=h0.reshape(-1,m).mean(1);v=h1.reshape(-1,m).mean(1)
                    err=.5*((u>.5).mean()+(v<=.5).mean())
                    group.append(dict(test=tag,cal=origin,method=k,n=m,groups=len(u),auc=auc(u,v),error=err,
                         fpr=(u>.5).mean(),fnr=(v<=.5).mean()))
                    for j,t in enumerate([.1,.5,.9]):
                        r=np.random.default_rng(49200000+10*j).random(len(x))
                        estimates=np.clip(np.where(r<t,h1,h0).reshape(-1,m).mean(1),0,1)
                        mc.append(dict(test=tag,cal=origin,method=k,n=m,groups=len(u),theta=t,est=estimates.mean(),
                              rmse=np.sqrt(np.mean((estimates-t)**2))))
        print('test',tag,flush=True)
        save('detection',stats);save('detection_group',group);save('proportions',mc)
if __name__=='__main__':
    record('action_check',null_efficiency())
    validate_coeff()
    evaluate()
