"""Out-of-sample posterior scores with hard, null-replay and independent weak controls."""
from orconfirm_net import *
COL=('gain_replay','gain_joint','gain_hard','mse_replay','mse_joint','mse_hard')

def null_test(c):
    from counterexample_joint import labels
    from period_bounded import simulate
    from origin_supervise import static_law
    m,i,u=c
    tau=DURATIONS[i]
    batch=[]
    check=np.zeros(2)
    for j in range(NTEST//BATCH):
        d,t=sample(m,base(c)+10000+j,tau)
        yn=simulate(d,m,0.,tau)[0]
        y,a,peak=labels(d,m,t,tau)
        # Same empirical observation in both estimates. Null replay uses only
        # the original seed, all physical innovations held fixed while theta=0.
        if j==0:
            raw=simulate(d,m,t,tau)[0]
            check[0]=abs(raw-y).max()
        law=static_law(d,m,y,tau)
        jt,err=stable(law,t,a['force_clock'],j==0)
        check[1]=max(check[1],err)
        batch.append([t,y,yn,jt])
    assert check[0]<1.e-7
    theta,y,nul,joint=[np.concatenate(col)for col in zip(*batch)]
    return (pr.features(y,m,tau),pr.features(nul,m,tau),theta,joint,check)
def integrate(x,coef,n=64):
    # Log normalizer and physical theta mean, relative to the uniform prior.
    t,w,p=rule(n)
    terms=curve(x,AMP*t[None,:])+w
    result=np.empty((len(coef),len(terms),2))
    for j,c in enumerate(coef):
        ell=terms+c@p
        r=ell.max(axis=1,keepdims=True)
        wt=np.exp(ell-r)
        z=wt.sum(1)
        result[j,:,0]=r[:,0]+np.log(z)
        result[j,:,1]=AMP*(wt@t)/z
    return result
def precise(x,coef,all64=True):
    n=len(x['odd'])
    output=np.empty((len(coef),n,2))
    err=np.zeros(2)
    # Include the 32 highest-curvature / extreme-linear-score cases in every
    # check. Use a common adaptive grid on all methods if the check fails.
    maxterm=np.maximum(np.max(abs(x['odd'][:,5:7]),axis=1),np.max(x['even'][:,5:7],axis=1))
    check=np.unique(np.r_[np.arange(min(n,128)),np.argsort(maxterm)[-32:]])
    order=64
    while True:
        for j in range(0,n,1024):
            sel=slice(j,j+1024)
            output[:,sel]=integrate({k:v[sel]for k,v in x.items()},coef[:,sel],order)
        ref=integrate({k:v[check]for k,v in x.items()},coef[:,check],order*2)
        err=abs(output[:,check]-ref).max(axis=(0,1))
        if err.max()<1.e-9:break
        if order>=512:raise ArithmeticError('Unresolved normalization')
        order*=2
    return output,err,order
def row_scores(x,nul,theta,joint,models):
    co=np.stack([head(x,models.get(k))for k in ALL])
    co_null=np.stack([head(nul,models.get(k))for k in ALL])
    y,err1,n1=precise(x,co)
    null,err0,n0=precise(nul,co_null)
    z=y[:,:,0];mu=y[:,:,1];mu0=null[:,:,1]
    hardpoly=pol(theta)
    hard=np.einsum('mni,ni->mn',co,hardpoly)+curve(x,theta[:,None])[:,0]-z
    replay=hard-np.einsum('mni,ni->mn',co_null,hardpoly)
    weak=hard+np.einsum('mni,ni->mn',co,joint-hardpoly)
    mse=(mu-theta[None,:])**2
    nullm=mse+2.*theta[None,:]*mu0
    wmse=mse-2.*mu*(AMP*joint[:,0]-theta)[None,:]
    out=np.stack([replay,weak,hard,nullm,wmse,mse],axis=2)
    assert np.isfinite(out).all()
    # Check every paired estimator through the direct contrast formulas.
    a=co[0]-co[1]
    b=co_null[0]-co_null[1]
    diff=z[0]-z[1]
    e=mu[0]-mu[1]
    sm=mu[0]+mu[1]
    alt=np.column_stack([np.sum((a-b)*hardpoly,axis=1)-diff,np.sum(a*joint,axis=1)-diff,
             np.sum(a*hardpoly,axis=1)-diff,e*(sm-2.*theta)+2.*theta*(mu0[0]-mu0[1]),
             e*(sm-2.*AMP*joint[:,0]),e*(sm-2.*theta)])
    err_alt=abs(alt-(out[0]-out[1])).max()
    assert err_alt<1.e-9
    return out,np.r_[err1,err0,n1,n0,err_alt]
def scoring(c):
    models=load(fitted(c))
    assert tuple(models['case'])==c and models['hash']==HASH and base(c)==models['seed']
    assert tuple(models['keys'])==ALL and int(models['steps'])==STEPS
    x,nul,theta,joint,checks=null_test(c)
    out,numeric=row_scores(x,nul,theta,joint,models)
    tech=np.array([[a,models[k]['natural_gradient_m2'],*models[k]['target_m2'],models[k]['export']]
                          for k in METHODS for a in [float(models[k].get('score_m2',0.))]])
    difference=out[0]-out[1]
    cov=np.cov(difference.T)
    d=dict(seed=base(c),case=c,keys=np.array(ALL),cols=np.array(COL),hash=HASH,stat=out.mean(axis=1),
           cov=cov,n=NTEST,train=N,first=out[:,:32],mom=tech,check=np.r_[models['checks'],checks,numeric])
    dump(scored(c),d)
def run(worker=0,total=1):
    for j,c in assigned(worker,total):
        if not fitted(c).exists()or scored(c).exists():continue
        t=time.perf_counter()
        scoring(c)
        if j%(6*total)<total:print(j,c,round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
