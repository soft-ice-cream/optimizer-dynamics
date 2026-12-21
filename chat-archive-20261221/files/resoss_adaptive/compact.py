"""Compress the angular posterior to two inexpensive, phase-equivariant directions."""
from clock_likelihood import *
from scipy.special import expit

def contractions(x,eps,lam,dual=False):
    # Fast estimate of the two possible clocks. No full mixture or angular integration.
    r=abs(x)
    unit=x/np.maximum(1.e-10,r)
    z=unit[:,:,1]*unit[:,:,0].conj()**2
    h=z@TRAP
    h=np.where(abs(h)>1.e-10,hs.unit(h),z[:,0])
    u=.5*(z[:,1:]+z[:,:-1])*h[:,None].conj()
    y=.5*(r[:,1:]+r[:,:-1])
    I=np.maximum(y.mean(1),.2)**2
    dr=np.diff(r,axis=1)
    wr=dr+.1375*eps*y
    q=.1375*.465*eps
    # Use the same measurement-variance estimator as the teacher.
    v=.8*((np.diff(dr,axis=1)**2).mean(1)-2*q)/6.+.2*(.018**2+.018*.16+.16**2)/3.
    v=np.clip(v,.018**2,.16**2)
    delta=z[:,1:]*z[:,:-1].conj()
    dpsi=np.angle(delta)
    eig,U=times(eps)
    W=np.zeros(len(x),complex);B=np.zeros_like(W);D=np.zeros(len(x))
    k=eps*lam*np.sqrt((.28**2+.28*.96+.96**2)/3.)/np.sqrt(2.)
    a,b=y.transpose(2,0,1)
    p=k*a*b;s=.5*k*a*a
    # Radial field coefficients at the two modes are i*p*u and -i*s*u.
    for j,field in enumerate((1j*p*u,-1j*s*u)):
        g=field@U
        prec=1./(q+v[:,[j]]*eig)
        t=g*prec
        W+=(t*(wr[:,:,j]@U)).sum(1)
        B+=(t*g).sum(1)
        D+=(t*g.conj()).sum(1).real
    # Relative angular field survives a shared stochastic clock.
    zeta=u*(s/np.maximum(b,.2)-2*k*b)
    g=zeta@U;Y=dpsi@U
    ratio=np.array([4.,1.])/I
    var=(q*ratio.sum(1))[:,None]+((ratio*v).sum(1))[:,None]*eig
    ones=U.sum(0)
    c=(1.3*eps)**2/3.
    def spectral(var):
        precision=1./var
        t=precision*ones
        z=c/(1.+c*(t@ones))
        def apply(f):return f*precision-((t*f).sum(1)*z)[:,None]*t
        ll=-.5*((apply(Y)*Y).sum(1)+np.log(var).sum(1)+np.log(c/z))
        return apply,ll
    apply,ll=spectral(var)
    _,base=spectral(var+8*eps*1.125**2)
    P=apply(g)
    wp=(P*Y).sum(1);bp=(P*g).sum(1);dp=(P*g.conj()).sum(1).real
    prob=expit(ll-base)
    if dual:
        # Estimate phase diffusion on the individual angle paths.
        phase=np.angle(unit[:,1:]*unit[:,:-1].conj())
        C=(phase*phase).mean(1)
        basevar=(q+2*v)/I
        measured=.5*((C[:,0]-basevar[:,0])+.25*(C[:,1]-basevar[:,1]))
        rate=np.clip(.7*measured+.3*eps*1.125**2,.5**2*eps,1.75**2*eps)
        wi=np.zeros_like(W);bi=np.zeros_like(B);di=np.zeros_like(D)
        for j,field in enumerate((k*b*u,s*u/np.maximum(b,.2))):
            H=field@U
            obs=phase[:,:,j]@U
            V=(q+v[:,[j]]*eig)/I[:,[j]]+rate[:,None]*(1 if j==0 else 4)
            L=H/V
            if j==1:
                t=ones/V
                L-=((L@ones)*c/(1.+c*(t@ones)))[:,None]*t
            wi+=(L*obs).sum(1)
            bi+=(L*H).sum(1)
            di+=(L*H.conj()).sum(1).real
        return h*h,W,B,D,wp,bp,dp,wi,bi,di,prob,ll-base,I,v,abs(z@TRAP),C,rate
    return h*h,W,B,D,wp,bp,dp,prob,ll-base,I,v,abs(z@TRAP)
def axes(W,B,D):
    # A bounded quadratic direction from the local expansion. Input scale includes rms interaction.
    t=abs(W)**2
    A=W*W-B
    div=8.+t+.5*D
    score=A/div
    f=[np.log1p(t),np.log1p(D),np.log1p(abs(B)),abs(score),np.log1p(abs(A)),
        (W*W*B.conj()).real/(1.+t*abs(B)),(t-D)/(1.+D)]
    return score,f
def design_fast(x,eps,lam):
    h,W,B,D,w,b,d,p,ll,I,v,lock=contractions(x,eps,lam)
    a,fa=axes(W,B,D)
    c,fc=axes(W+w,B+b,D+d)
    primary=np.column_stack([h*a,h*c])
    logit=np.clip(ll/6.,-5.,5.)
    f=np.column_stack(fa+fc+[p,logit,I,v,lock,np.log1p(abs(w)),np.log1p(d)])
    return primary,f,p
def fast_analytic(z):
    A,f,p=z
    return (1.-p)*A[:,0]+p*A[:,1]
def net_forward(z,model):
    A,f,p=z
    q=sc.forward((f-model['mx'])/model['sx'],model['w'])[0]+np.column_stack([1.-p,p])
    return (A*q).sum(1)
def loss_grad(z,y,w):
    A,x,p=z
    t,a,b=sc.forward(x,w)
    q=t+np.column_stack([1.-p,p])
    e=(A*q).sum(1)-y
    v=(A*e.conj()[:,None]).real/len(y)
    j=(v@w[4].T)*(1.-b*b)
    k=(j@w[2].T)*(1.-a*a)
    return .5*(abs(e)**2).mean(),[x.T@k,k.sum(0),a.T@j,j.sum(0),b.T@v,v.sum(0)]
def train(z,y,seed,steps=900,h=24,lr=.003,rows=384):
    A,F,P=z
    mx,sx=F.mean(0),F.std(0)+1.e-6
    X=(F-mx)/sx
    g=np.random.default_rng(seed)
    w=sc.init(X.shape[1],h,2,g)
    u=[np.zeros_like(x) for x in w];v=[x.copy() for x in u]
    for j in range(steps):
        ix=g.integers(0,len(X),size=rows)
        _,gs=loss_grad((A[ix],X[ix],P[ix]),y[ix],w)
        step=lr*(.03+.485*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q
            u[i]=.999*u[i]+.001*q*q
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(u[i]/(1-.999**(j+1)))+1.e-8)
    return dict(mx=mx,sx=sx,w=w)
def fast_integral(z,points=12):
    h,W,B,D,w,b,d,p,*_=z
    u=np.exp(2j*np.pi*np.arange(points)/points)
    def branch(t,v,q):
        expo=(t[:,None]*u-.25*v[:,None]*u**2).real
        f=np.exp(expo-expo.max(1,keepdims=True))
        return h*(f@u.conj()**2)/f.sum(1)
    return (1.-p)*branch(W,B,D)+p*branch(W+w,B+b,D+d)
def check():
    x=paths(512,602000000,.06,.5,'raw')[:,0]
    z=design_fast(x,.06,.5);y=score(x,.06,.5)
    a=train(z,y,602000200,steps=8)
    v=net_forward(z,a)
    g=np.random.default_rng(602000202)
    r=np.exp(1j*g.normal(size=(len(x),1,2)))
    u=design_fast(x*r,.06,.5)
    ph=(r[:,0,1]*r[:,0,0].conj()**2)**2
    eq=abs(net_forward(u,a)-ph*v).max()
    w=a['w'];q=z[0],(z[1]-a['mx'])/a['sx'],z[2]
    loss,gs=loss_grad(q,y,w)
    err=[]
    for _ in range(5):
        d=[g.normal(size=u.shape) for u in w]
        def R(t):return loss_grad(q,y,[b+t*c for b,c in zip(w,d)])[0]
        err.append(abs((R(1.e-6)-R(-1.e-6))/2.e-6-sum((b*c).sum() for b,c in zip(gs,d))))
    r=dict(equivariance=eq,gradient=max(err),loss=abs(loss-.5*np.mean(abs(v-y)**2)))
    assert max(r.values())<1.e-7
    print(r);record('compact_check',r)
if __name__=='__main__':check()
