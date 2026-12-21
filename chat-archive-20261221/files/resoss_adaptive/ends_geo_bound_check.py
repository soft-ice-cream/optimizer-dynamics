"""Independent checks of the change of variables, posterior index, and bounds."""
from itertools import product
from common import np,save
from scipy.special import logsumexp
from period_core import draws,S
from period_bounded import simulate
from ends_geo_dev import DESIGN
import ends_geo_bound as bound
import ends_geo_bound_chart as chart

def atom():
    """Finite enumeration, including a proposal atom outside the target."""
    p=np.array([.17,.52,.31,0.])
    r=np.array([-.98,.23,.92,0.])
    q=np.array([.51,.10,.31,.08])
    f=.37;target=p@r
    prev=np.inf;rows=[]
    for count in range(1,6):
        ids=np.array(list(product(range(4),repeat=count)))
        prob=p[ids[:,0]]*np.prod(q[ids[:,1:]],axis=1)
        ids=ids[prob>0.];prob=prob[prob>0.]
        logw=np.full(4,-np.inf);logw[:3]=np.log(p[:3]/q[:3])
        b=dict(logw=logw[ids],label=r[ids],M=np.ones(len(ids)))
        z,pi=bound.posterior(b)
        obs=np.full(len(z),f)
        out=bound.scores(b,obs,shrink=.75)
        rr=bound.omit(b,obs,shrink=.75)[:,0]
        upper=prob@out['upper'];loo=prob@out['loo']
        error=max(abs(prob@z-target),abs(prob@((r[ids[:,0]]-z)*z)),
                  abs(prob@out['lower']-bound.reward(np.array([f]),np.array([target]))[0]),
                  abs(loo-prob@bound.reward(rr,r[ids[:,0]])))
        bayes=float(bound.gain(np.array(target)))
        assert error<1.e-12 and loo<=bayes+1.e-12 and bayes<=upper+1.e-12 and upper<=prev+1.e-12
        prev=upper
        rows.append(dict(count=count,upper=upper,true=bayes,loo=loo,error=error))
    return rows

def static_integral():
    """Check both levels of nuisance weighting by quadrature and enumeration."""
    rng=np.random.default_rng(3007100000)
    hist=rng.dirichlet(np.ones(14),size=(3,2))
    x,w=chart.quad.legendre(10)
    sig=chart.LO*np.exp(np.log(chart.HI/chart.LO)*(np.arange(14)[:,None]+x)/14.)
    sig=sig.ravel()
    p=np.repeat(hist,len(x),axis=2)*np.tile(w,14)
    s=np.stack(np.meshgrid(sig,sig,indexing='ij'),axis=-1).reshape(-1,2)
    err=0.
    for h in range(len(hist)):
        ratio=chart._prior_over_proposal(np.broadcast_to(hist[h],(len(s),2,14)),s)
        weight=np.exp(ratio)*np.outer(p[h,0],p[h,1]).ravel()
        err=max(err,abs(weight.sum()-1.),abs(weight@s[:,0]-(chart.LO+chart.HI)/2.))
    q=np.array([.4,.17,.43]);p=np.array([.1,.37,.53]);L=np.array([.31,.99,.78])
    for k in (1,2,4):
        s=np.zeros_like(q)
        for ids in product(range(3),repeat=k):
            a=np.array(ids);b=p[a]*L[a]/q[a]
            for j in range(k):s[a[j]]+=np.prod(q[a])*b[j]/b.sum()*b.mean()
        err=max(err,np.max(abs(s-p*L)))
    assert err<1.e-12
    return err

def bridge_test(m,shared):
    """Compare a complete basis of the affine sampler against dense Gaussian conditioning."""
    n=1;K=3;tau=.25
    seed=3007110000+1000*m+int(shared)
    d=draws(n,K,m,seed,clock='shared'if shared else'independent')
    y=simulate(d,m,.8,tau)[0]
    s=chart.prepare(y,m,tau)
    obs=s['p']['obs'];r=s['p']['r']
    static=chart.static(d)[0]
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4));scale=np.empty((K,4))
    chart._system(0,static,r,*s['G'],s['eps'],C,mean,scale)
    nb=1 if shared else 2
    k0=2*K*S;k1=k0+nb*K*S;N=k1+4*K
    # Direct matrix from innovations to period contrasts. Last basis point
    # is zero and hence identifies the affine conditional mean.
    Q=np.vstack([np.eye(N),np.zeros((1,N))])
    xi=Q[:,:k0].reshape(-1,K,2,S).copy()
    clk=Q[:,k0:k1].reshape(-1,K,nb,S).copy()
    if shared:clk=np.repeat(clk,2,axis=2)
    eta=Q[:,k1:].reshape(-1,K,4).copy()
    E=np.zeros((N+1,K,2,4))
    for l in range(2):
        for j in range(2):
            a=2*l+j
            h=np.sqrt(static[l]*static[l+2])
            for b in range(2):
                E[:,:,b,a]=h*np.einsum('nks,ks->nk',xi[:,:,l],s['U'][0,:,0,b,a])
                E[:,:,b,a]+=static[5]*np.einsum('nks,ks->nk',clk[:,:,l],s['U'][0,:,1,b,a])
    E[:,:,0]+=scale*eta
    E[:,:,1]-=scale*eta
    A=(E[:-1,:-1,1]+E[:-1,1:,0]).reshape(N,-1).T
    ydiff=(np.diff(obs[0],axis=0)-mean[:-1,1]-mean[1:,0]).ravel()
    B=A@A.T
    posterior=Q+(np.linalg.solve(B,ydiff[:,None]-A@Q.T).T@A)
    true=-.5*(np.linalg.slogdet(B)[1]+ydiff@np.linalg.solve(B,ydiff))
    est=chart._statics(np.array([0]),static[None],obs,r,*s['G'],s['eps'])[0]
    x=np.empty((N+1,4))
    energy,check=chart._condition(np.zeros(N+1,dtype=int),np.tile(static,(N+1,1)),obs,r,
                   *s['G'],s['eps'],s['U'],xi,clk,eta,x,False)
    post=np.column_stack([xi.reshape(N+1,-1),clk[:,:,:nb].reshape(N+1,-1),eta.reshape(N+1,-1)])
    initial=obs[0,0]-mean[0,0]-posterior@E[:-1,0,0]
    err=[abs(est-true),np.max(abs(posterior-post)),np.max(abs(initial-x)),
         check.max(),np.max(abs(energy-(eta*eta).sum((1,2))))]
    assert max(err)<1.e-8
    return dict(m=m,shared=int(shared),evidence=err[0],noise=err[1],intercept=err[2],
                project=err[3],energy=err[4],dimension=N)

def replay_test(i):
    m,K,c=DESIGN[i];tau=c/K
    seed=3007120000+i
    d=draws(32,K,m,seed)
    b=bound.feedback.bundle(d,m,tau,np.random.default_rng(seed+1000),details=True,cap=1.)
    y,M,r=bound.feedback.draw(b)
    z=chart.planted(d,b)
    a=bound.replay(y,m,tau,**z,details=True)
    # Verify both physical paths independently with the original simulator.
    x=z['x'];vel=b['heat'];clock=b['clk']
    score=np.zeros((len(x),2));path_error=0.
    for side,key in enumerate(('xp','xn')):
        t=(1.-2.*side)*bound.AMP
        x0=b[key]
        xi=z['xi']-t*vel
        w=z['clk']-t*clock
        row=(np.sqrt(2.)*x0.real,-np.sqrt(2.)*x0.imag)+d[2:7]+(xi,w,np.zeros_like(d[9]))
        clean=simulate(row,m,t,tau)[0]
        path_error=max(path_error,np.max(abs(clean-a['f'][:,:,side])))
        iv=xi**2-z['xi']**2
        cv=w**2-z['clk']**2
        cv[chart.mask(d),:,1,:]=0.
        score[:,side]=b['jp' if side==0 else 'jn']-.5*(iv+cv).sum((1,2,3))
        score[:,side]-=.5*np.sum(abs((y-clean)/d[6][:,None,:])**2,axis=(1,2))
    diag=abs(logsumexp(score,axis=1)-np.log(2.)-a['logdensity'])
    s0=abs(np.tanh(.5*(score[:,0]-score[:,1]))-a['sign'])
    err=[path_error,diag.max(),s0.max(),np.max(abs(r-a['sign']))]
    if max(err)>1.e-7:raise ArithmeticError((i,err))
    return dict(i=i,m=m,K=K,c=c,seed=seed,path=err[0],logweight=err[1],sign=err[2],teacher=err[3])

def run():
    rows=atom();save('ends_geo_bound_atoms',rows)
    print('atoms',max(z['error']for z in rows),'static',static_integral(),flush=True)
    rows=[bridge_test(m,h)for m in (1,2,3)for h in (False,True)]
    save('ends_geo_bound_bridge',rows)
    print('bridge',max(z['noise']for z in rows),flush=True)
    rows=[replay_test(i)for i in range(len(DESIGN))]
    save('ends_geo_bound_replay',rows)
    print('replay',*[max(z[k]for z in rows)for k in ('path','logweight','sign','teacher')],flush=True)
if __name__=='__main__':run()
