"""Independent moment checks, exact one-frame risks, information boundaries."""
from rotorx_moment import *
from rotorx_pre import visible
from rotorx_spectral import rtable
from scipy.integrate import quad
from scipy.special import i0e,i1e,gammaln
def one_frame(m,C,S,V):
    n=m+1
    a=np.arange(n)
    r=np.exp(-.5*((m-a)**2*C+a*a*S+V))
    K=np.exp(-.5*(a[:,None]-a[None,:])**2*(C+S))
    def best(sel):
        k=K[np.ix_(sel,sel)]
        y=r[sel]
        return 1.-y@np.linalg.solve(k,y)
    edge=best([0,m])
    full=best(np.arange(m+1))
    c=C+S
    alpha=m*C/c
    scale=np.exp(-.5*(V+m*m*C*S/c))
    def optimal(period):
        x=np.linspace(-np.pi/period,np.pi/period,8192,endpoint=False)
        q=x[:,None]+2.*np.pi/period*np.arange(-32,33)
        p=np.exp(-.5*q*q/c)
        mass=p.sum(1)
        y=(p*char(alpha*q)).sum(1)
        return 1.-scale**2*np.sum(abs(y)**2/mass)/mass.sum()
    true=optimal(1);restricted=optimal(m)
    assert -1.e-10<=true and true<restricted+1.e-10 and restricted<=edge+1.e-10
    assert full<edge+1.e-10 and full>=true-1.e-10
    if min(C,S)>0 and abs(round(alpha)-alpha)<1.e-10:
        assert abs(true-full)<1.e-10 and abs(true-1.+scale**2)<1.e-10
    return dict(m=m,C=C,S=S,V=V,alpha=alpha,edges=edge,half=best([0,m//2,m]),
                full=full,optimal=true,power_only=restricted)
def finite(m,N=131072):
    t=H+3
    rng=np.random.default_rng(2300200000+m)
    p=np.array([[.05,.006,.012,.003,.09,.06,.22]])
    wx=.17;wy=.12*m
    A=grid(DEFAULT,lift_def(m,'half'),m,t,'half')[-1]
    K,r=matrices(p,A,reg=0.)
    K=K[0];r=r[0]
    reg=2.e-5
    theory=np.linalg.solve(K+reg*np.eye(len(K)),r)
    km=np.zeros_like(K,dtype=complex);rm=np.zeros_like(r,dtype=complex)
    allerr=[]
    for sl in parts(N,2048):
        n=sl.stop-sl.start
        normal=lambda k:rng.normal(size=(n,k))
        cc,cr,bx,by,sx,sy,tail=np.sqrt(p[0])
        j=np.arange(t+1)
        common=normal(1)*np.pi+(wx+bx*normal(1))*j+cc*normal(t+1).cumsum(1)
        slow=normal(1)*np.pi+(wy-m*wx+by*normal(1))*j+cr*normal(t+1).cumsum(1)
        x=char(common[:,:H]+sx*normal(H))
        f=char(common[:,-1]+tail*normal(1)[:,0])
        seq=char(m*common+slow+sy*normal(t+1))
        y=seq[:,:H];truth=seq[:,-1]
        # Independent explicit products, using powers rather than angle branches.
        obs=np.column_stack([y*(f[:,None]*x.conj())**a*char((wy-a*wx)*(t-I))for a in (0,m//2,m)])
        km+=obs.conj().T@obs/N
        rm+=obs.conj().T@truth/N
        allerr.append(abs(obs@theory-truth)**2)
        if not sl.start:
            a,values,sol,prod=lifted(x,y,f,np.full(n,wx),np.full(n,wy),np.tile(p,(n,1)),m,t,'half',details=True)
            e1=float(abs(prod-obs).max());e2=float(abs(a-obs@theory).max())
            assert max(e1,e2)<1.e-11
    loss=np.concatenate(allerr)
    expected=1.-2.*theory@r+theory@K@theory
    stderr=loss.std(ddof=1)/np.sqrt(N)
    z=(loss.mean()-expected)/stderr
    assert abs(z)<6. and max(abs(km-K).max(),abs(rm-r).max())<.025
    return dict(m=m,n=N,reg=reg,gram=abs(km-K).max(),cross=abs(rm-r).max(),product=e1,predict=e2,
                theory=expected,empirical=loss.mean(),se=stderr,z=z)
def validate():
    rows=[finite(m)for m in (2,3,4)]
    print(rows,flush=True)
    write('moment_check',rows)
    a=[one_frame(m,c,s,v)for m in (2,3,4)for c,s,v in (
        (.5,.5,0.),(.3,.3,.1),(.03,.03,.01),(.05,.4,.1),(.4,.05,.1),(.0,.2,.1),(.2,0.,.1))]
    write('one_frame',a)
    print(a[:2])
    # Reintegrate the projected-normal factor without Laguerre quadrature.
    rows=[]
    for n in (12,13):
        for ratio in (1.e-7,1.e-4,.002,.013,.025,.11,.5,3.,15.,200.):
            def f(x):
                p=np.exp(-x+(n-1.)*np.log(x)-gammaln(n))
                v=.5*ratio*x
                return p*np.sqrt(.5*np.pi*v)*(i0e(v)+i1e(v))
            exact=quad(f,0.,np.inf,epsabs=1.e-13,epsrel=1.e-13)[0]
            lookup=np.interp(ratio,*rtable(n))
            rows.append(dict(n=n,ratio=ratio,actual=lookup,exact=exact,error=abs(lookup-exact)))
    print('lookup',max(x['error']for x in rows))
    assert max(x['error']for x in rows)<1.e-5
    write('bessel_check',rows)
    leak=[]
    for m in (2,3,4):
        ds=data('dev2',False)
        z=ds['hist'][:12];u=ds['ref'][:12]
        src=visible(z,u,m)
        for j in range(4):
            uu=u.copy()
            uu[:,np.arange(4)!=j]*=2.4+1.05j
            dst=visible(z,uu,m)
            change=max(float(abs(src[k][:,j]-dst[k][:,j]).max())for k in src)
            assert change<1.e-6
            leak.append(dict(m=m,h=HORIZONS[j],other_query=change))
    write('query_check',leak)
if __name__=='__main__':validate()
