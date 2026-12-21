"""Direct tests of deterministic prior charts and their conditional labels."""
from common import np,save
from scipy.special import roots_legendre,roots_jacobi,betainc,betaincinv
from scipy.integrate import quad
from gramaudit_orbit import chart,uniform,beta,triangular,posterior


KEY=3180977400


def test(n=2048):
    rng=np.random.default_rng(KEY)
    q,w=roots_legendre(128)
    h=.5*(1.+q)
    w=w*.5
    f=lambda x:np.exp(x)*np.cos(12.*x)+np.sin(7.*x+.1)
    exact=quad(lambda x:.5*f(x),-1.,1.,epsabs=1.e-13,epsrel=1.e-13)[0]
    rows=[]
    for k in range(2,17):
        t=rng.uniform(-1.,1.,n)
        nodes,p=uniform(t,k,generic=True)
        match=np.max(np.min(abs(nodes-t[:,None]),axis=1))
        assert np.min(p)>0. and np.max(abs(nodes))<=1.+1.e-12
        parity=max(np.max(abs(np.sum(p*nodes**j,axis=1)-(1-j%2)/(j+1)))for j in range(k))
        q,z=chart(k,h)
        q1,z1=uniform(q.ravel(),k,generic=True)
        reanchor=np.max(abs(q1-np.repeat(q,k,axis=0)))
        rprob=np.max(abs(z1-np.repeat(z,k,axis=0)))
        fast,fp=uniform(t,k)
        fast_node=np.max(abs(fast-nodes))
        fast_prob=np.max(abs(fp-p))
        physical=abs(np.sum(w[:,None]*z*f(q))-exact)
        equal=abs(np.sum(w[:,None]*f(q))/k-exact)
        # Integrate a non-polynomial of the label over a separate known-likelihood
        # reading. Conditional normalization is deliberately tested on skewed charts.
        xi=rng.standard_normal((n,5,3))
        xi[:,:,2]=np.abs(xi[:,:,2])
        lh=np.exp(rng.normal(size=(n,5)));lh/=lh.sum(axis=1,keepdims=True)
        ll,h0,j=xi.transpose(2,0,1)
        scale=.37
        calc=posterior(xi,t,nodes,p,scale,lh)
        direct=[]
        for sign in (1.,-1.):
            x=sign*nodes
            q0=scale*(x-sign*t[:,None])
            ratio=np.stack([np.exp(ll+h0*v[:,None]-.5*j*v[:,None]**2)for v in q0.T],axis=2)
            pp=np.sum(ratio*lh[:,:,None],axis=1)*p
            direct.append((x*pp).sum(axis=1)/pp.sum(axis=1))
        post=np.max(abs(np.array(direct)-np.array(calc)))
        central=posterior(xi,t,nodes,p,1.e-14,lh)
        softmax=lh*np.exp(ll)
        score=(softmax*h0).sum(1)/softmax.sum(1)
        m2=(nodes*nodes*p).sum(1)
        small=np.max(abs(np.asarray(central)/1.e-14-score*m2))
        checks=(match,parity,reanchor,rprob,fast_node,fast_prob,physical,post,small)
        assert max(checks)<1.e-10,(k,checks)
        rows.append(dict(k=k,n=n,seed=KEY,match=match,pmin=np.min(p),moment=parity,
                         reanchor=reanchor,rprob=rprob,fast_node=fast_node,fast_prob=fast_prob,
                         integral=physical,equal_bias=equal,post=post,small=small))
    save('gramaudit_orbit_check',rows)
    print('Jacobi', {k:max(r[k]for r in rows)for k in rows[0] if k not in ('seed','n','k')})
    return rows


def symmetric(n=2048):
    # Integrate first on the prior CDF restricted to each side of the
    # positive radial threshold. The second independent check reconstructs
    # the other branch by direct weighted quadrature of its density deficit.
    rng=np.random.default_rng(KEY+1)
    rows=[]
    powers=(.5,1.,1.5,2.,4.)
    for alpha in (*powers,'triangular'):
        if isinstance(alpha,str):
            fn=triangular
            v=1./6.
            cdf=lambda x:1.-(1.-x)**2
            inv=lambda u:1.-np.sqrt(1.-u)
            pdf=lambda x:2.*(1.-x)
        else:
            fn=lambda t:beta(t,alpha)
            v=1./(2*alpha+1.)
            cdf=lambda x:betainc(.5,alpha,x*x)
            inv=lambda u:np.sqrt(betaincinv(.5,alpha,u))
            pdf=lambda x:(1.-x*x)**(alpha-1.)
        r=np.sqrt(v)
        y=rng.uniform(1.e-5,1.-1.e-5,n)
        t=inv(y)*np.sign(rng.uniform(-1.,1.,n))
        x,w=fn(t)
        x1,w1=fn(x.ravel())
        match=np.max(np.min(abs(x-t[:,None]),axis=1))
        parity=max(np.max(abs(np.sum(w*x**j,axis=1)-u))for j,u in enumerate((1.,0.,v,0.)))
        reanchor=np.max(abs(x1-np.repeat(x,4,axis=0)))
        rprob=np.max(abs(w1-np.repeat(w,4,axis=0)))
        # Check roots against independent quadrature in the radial variable.
        error=max(abs(quad(lambda z:(v-z*z)*pdf(z),a,b,epsabs=1.e-13)[0])
                  for a,b in x[:100,2:])
        f=lambda y:np.exp(.75*y)*np.cos(9.*y)
        nodes,wt=roots_legendre(512)
        numerator,expansion=0.,0.
        for a,b in ((0.,cdf(r)),(cdf(r),1.)):
            y=.5*(a+b)+.5*(b-a)*nodes
            q=inv(y)
            z,p=fn(q)
            numerator+=.25*(b-a)*np.sum(wt*(f(q)+f(-q)))
            expansion+=.5*(b-a)*np.sum(wt[:,None]*p*f(z))
        # Inverse CDF quadrature converges slowly near an endpoint
        # of a density vanishing there. This test has a separate tolerance.
        assert max(match,parity,error)<3.e-11,(alpha,match,parity,error)
        assert max(reanchor,rprob)<2.e-6,(alpha,reanchor,rprob)
        assert abs(numerator-expansion)<1.e-5,(alpha,numerator-expansion)
        rows.append(dict(alpha=alpha,n=n,seed=KEY+1,match=match,pmin=w.min(),
                         moment=parity,reanchor=reanchor,rprob=rprob,integral=abs(numerator-expansion),
                         deficit=error))
    save('gramaudit_orbit_symmetric',rows)
    print('symmetric',{k:max(r[k]for r in rows)for k in rows[0] if k not in ('seed','n','alpha')})
    return rows


def misspecification():
    # An unweighted candidate set can be centered and still give the wrong
    # degree-two moment. Here its implied prior density is also different.
    f=lambda t:np.exp(t)*np.cos(12.*t)+np.sin(7.*t+.1)
    rows=[]
    for k in (3,4,6):
        q,w=roots_legendre(256)
        x,p=chart(k,.5*(q+1.))
        h=.5*w
        pos=np.max(abs(np.sum(x*x*p,axis=1)-1./3.))
        flat=np.max(abs((x*x).mean(1)-1./3.))
        actual=.5*np.dot(w,f(q))
        correct=np.sum(h[:,None]*f(x)*p)
        equal=np.sum(h[:,None]*f(x))/k
        # CDF transport preserves the marginal Beta distribution, while
        # the second conditional moment ceases to be constant.
        u=2.*betaincinv(2.,2.,.5*(x+1.))-1.
        error=np.sum(p*u*u,axis=1)-.2
        rows.append(dict(k=k,uniform=pos,equal=flat,nonpoly=abs(correct-actual),
                         equal_bias=equal-actual,beta_variation=np.sqrt(np.sum(h*error**2)),
                         beta_mean=np.sum(h*error)))
        assert pos<1.e-11 and flat>1.e-3
    save('gramaudit_orbit_wrong',rows)
    print('wrong',rows[-1])


if __name__=='__main__':
    test()
    symmetric()
    misspecification()
