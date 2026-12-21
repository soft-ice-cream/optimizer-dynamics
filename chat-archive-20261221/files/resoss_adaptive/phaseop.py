"""A phase-mixture transition model for a noisy resonant system.

Training observes the clock driving the simulator. Prediction marginalizes
the unobserved phase. The basic regression outputs conditional on (z,t) are
the first two moments about an input-dependent curve. This is a joint Gaussian
projection in a moving frame. It does not assume that the physical distribution
or its likelihood is Gaussian.
"""
from coframe_harmonic import *
from period_store import dump,load
SQ=np.sqrt(2.)
def clock_std(d):return d.nu*np.sqrt(d.tau)
def vectorize(D):
    n,K,L,R=D.shape
    m=R//2
    pos=D[:,:,:,m:];neg=D[:,:,:,:m][:,:,:,::-1]
    w=np.concatenate([pos+neg,1j*(pos-neg)],axis=3)
    u=np.stack([w.real,w.imag],axis=3).reshape(n,K,4,R)
    return u.transpose(0,2,1,3).reshape(n,4,K*R)
def columns(u):
    return np.concatenate([u.real,u.imag],axis=-1).reshape(len(u),-1)
def initial(d):
    N=d.K*S
    r=np.arange(N)/N
    freq=np.arange(2,2*d.m+1,2)
    u=(2.*np.pi/S)*np.arange(N)
    return r,freq,u
@lru_cache(None)
def mean_factors(d):
    r,freq,u=initial(d);s=clock_std(d)
    decay=np.exp(-.5*(s*freq)**2*(r*(1.-r))[:,None])
    return decay*phasor(u[:,None]*freq),r[:,None]*freq
def curves(d,angle):
    """E[clock modes | phi_N=angle]. Input in radians."""
    a,b=mean_factors(d)
    v=(a[None]*phasor(angle[:,None,None]*b)).reshape(len(angle),d.K,S,d.m)
    return columns(v.sum(2))
@njit
def _curve(mode,K,S,angles,coef):
    out=np.zeros((len(angles),K*mode*2))
    for i in range(len(angles)):
        v=2.*angles[i]/(K*S)
        a=complex(cos(v),sin(v));b=1.+0j
        for j in range(K*S):
            k=(j//S)*2*mode
            f=b
            for p in range(mode):
                h=coef[j,p]*f
                out[i,k+p]+=h.real;out[i,k+p+mode]+=h.imag
                f=f*b
            b*=a
    return out
def fast_curve(d,angle):
    return _curve(d.m,d.K,S,angle,mean_factors(d)[0])
def flatten_moments(H,J):
    # Input [K,m,K,m]. Output rows and columns in the order used by columns().
    K,m=H.shape[:2]
    w=np.empty((K,2*m,K,2*m))
    w[:,:m,:,:m]=.5*(H.real+J.real)
    w[:,m:,:,m:]=.5*(H.real-J.real)
    w[:,:m,:,m:]=.5*(J.imag-H.imag)
    w[:,m:,:,:m]=.5*(J.imag+H.imag)
    v=w.reshape(K*2*m,K*2*m)
    return .5*(v+v.T)
@lru_cache(12)
def phase_cov(d):
    """E Var(H | phi_N) exactly, summed over all ordered pairs of microsteps."""
    r,f,u=initial(d);s=clock_std(d)
    K,m=d.K,d.m
    C=np.minimum(r[:,None],r[None]);B=r[:,None]*r[None]
    H=np.zeros((K,m,K,m),complex);J=np.zeros_like(H)
    for i,n in enumerate(f):
        for j,h in enumerate(f):
            for w,v in ((-h,H),(h,J)):
                base=-.5*s*s*((n*n)*r[:,None]+(w*w)*r[None])
                p=np.exp(base-s*s*n*w*C)-np.exp(base-s*s*n*w*B)
                # Collapsing carrier phases before the matrix transformation.
                z=p*phasor(u*n)[:,None]*phasor(u*w)[None]
                v[:,i,:,j]=z.reshape(K,S,K,S).sum((1,3))
    G=flatten_moments(H,J)
    if np.linalg.eigvalsh(G).min()<-1.e-7:raise ArithmeticError('Clock covariance')
    return G
def heat_cov(g,d):
    # No terminal rotation; common angle harmonics alpha=0.
    A=g['A'];B=g['B']
    D,C=side(d,0.,True)
    f=lambda a,b:np.einsum('nkil,nkjl,l->nij',a,b,D)
    v=lambda a,b:np.einsum('nkil,nkjl,kl->nij',a,b,C)
    H=f(A,A.conj())+f(B,B.conj())+v(A,B.conj())+v(A,B.conj()).conj().transpose(0,2,1)
    J=f(A,B)+f(B,A)+v(A,A)+v(B.conj(),B.conj()).conj()
    return real_moment(H,J)
def heat_sample(g,q):
    u=q['heat']
    return stack(np.einsum('nkij,nkj->ni',g['A'],u)+np.einsum('nkij,nkj->ni',g['B'],u.conj()))
def mv(A,v):return (A@v[:,:,None])[:,:,0]
def frame(z,C):
    u=z/np.maximum(abs(z),1.e-12)
    B=asreal(np.where(abs(z)>1.e-12,u,1.+0j)[:,:,None]*np.eye(2),np.zeros((len(z),2,2)))
    L=B@np.linalg.cholesky(B.transpose(0,2,1)@C@B)
    return L,np.linalg.inv(L)
def setup_curve(z,t,d):
    if d.heat<=0.:raise ValueError('Positive thermal scale required for projection')
    g=prepare(z,t,d)
    D=vectorize(coefficients(g,t,d))
    C=heat_cov(g,d)
    P=(D@phase_cov(d))@D.transpose(0,2,1)
    V=C+P
    r=g['pos'][:,-1]
    L,W=frame(r,V)
    q=dict(z=z,t=t,last=r,D=D,heatcov=C,phasecov=P,L=L,W=W)
    return g,q
def displacement(a,d,phi):
    return mv(a['D'],fast_curve(d,phi))
def values(a,g,d,q,c):
    from coframe_harmonic import _phase
    angle=q['phi'][:,-1]
    u=stack(q['end']*phasor(-angle[:,None]*d.freq))
    R=stack(a['last'])
    B=displacement(a,d,angle)
    h=columns(_phase(c,d.nu*np.sqrt(d.h),d.m)[:,:,d.m:])
    f=mv(a['D'],h)
    e=heat_sample(g,q)
    x=mv(a['W'],u-R-B)
    y=mv(a['W'],e+f-B)
    return x,y,mv(a['W'],e),mv(a['W'],f-B)
def correction(x,y):
    return vector(x-y,outer(x,x)-outer(y,y))
def moments(x):
    return vector(x,outer(x,x)-np.eye(4))
def thermal_adjust(x,e,r,a):
    C=a['W']@a['phasecov']@a['W'].transpose(0,2,1)
    return vector(x-e,outer(x,x)-outer(e,e)-C)
def one(z,t,e,c,d,g,a):
    q=physical(z,t,e,c,d)
    x,y,v,r=values(a,g,d,q,c)
    return dict(raw=moments(x),full=correction(x,y),thermal=thermal_adjust(x,v,r,a),
                # Remove the heat-phase cross as well; keep the conditional clock fluctuation.
                mixed=thermal_adjust(x,v,r,a)-vector(0.*x,cross(v,r)),
                ref=moments(y),angle=q['phi'][:,-1],end=stack(q['end']),peak=q['peak'])
def check():
    from coframe_harmonic import _phase
    from numpy.polynomial.hermite_e import hermegauss
    rows=[]
    for m in (1,2,3):
        for K in (1,4,12):
            d=Spec(m=m,K=K,heat=.25)
            s=3640000000+100*m+K
            z,t=conditions(12,s)
            g,a=setup_curve(z,t,d)
            e,c=draws(len(t),d,s+50)
            q=physical(z,t,e,c,d)
            phi=q['phi'][:,-1]
            x,y,h,v=values(a,g,d,q,c)
            D=coefficients(g,t,d)
            w=unstack(random(q,D,c,d))*phasor(-phi[:,None]*d.freq)
            err=abs(stack(w)-mv(a['L'],v)-displacement(a,d,phi)).max()
            eq=abs(curves(d,phi)-fast_curve(d,phi)).max()
            # Independent explicit real thermal noise propagation.
            R=asreal(g['A'],g['B'])
            f=np.arange(d.K*S)*d.h
            T=np.zeros_like(a['heatcov'])
            angles=2.*np.pi/S*np.arange(S)
            b=d.factors[1]
            for j,r in enumerate(f):
                p=-angles[j%S]*d.freq
                V=np.zeros((4,4))
                for i,l in enumerate(d.freq):
                    u=-.5*b[i]**2*np.exp(2j*p[i]-2.*r*d.nu**2*l*l)
                    diag=.5*b[i]**2
                    V[2*i:2*i+2,2*i:2*i+2]=.5*np.array([[diag+u.real,u.imag],[u.imag,diag-u.real]])
                A=R[:,j//S]
                T+=A@V@A.transpose(0,2,1)
            th=abs(T-a['heatcov']).max()
            # Integrate the conditional mean product via terminal GH weights
            # and subtract it from the unconditional second moment.
            r,f,u=initial(d)
            h,p=hermegauss(112);p/=np.sqrt(2.*np.pi)
            curveset=curves(d,h*clock_std(d))
            angle=phasor(u[:,None]*f)
            # Direct independent-increment formula using earlier j and later k.
            H=np.empty((K,m,K,m),complex);J=np.empty_like(H)
            for i,j in np.ndindex(m,m):
                for sign,Q in ((1,J),(-1,H)):
                    n=f[i];l=sign*f[j]
                    y=r[:,None];xx=r[None]
                    var=(n+l)**2*np.minimum(y,xx)+n*n*np.maximum(y-xx,0.)+l*l*np.maximum(xx-y,0.)
                    off=angle[:,i,None]*(angle[:,j]if sign==1 else angle[:,j].conj())[None]
                    coef=off*np.exp(-.5*clock_std(d)**2*var)
                    Q[:,i,:,j]=coef.reshape(K,S,K,S).sum((1,3))
            diff=flatten_moments(H,J)-curveset.T@(p[:,None]*curveset)-phase_cov(d)
            pe=abs(diff).max()
            G=a['W']@(T+a['phasecov'])@a['W'].transpose(0,2,1)
            whitening=abs(G-np.eye(4)).max()
            row=dict(m=m,K=K,osc=err,curve=eq,thermal=th,phase=pe,white=whitening)
            print(row,flush=True);rows.append(row)
            assert max(err,eq,th,pe,whitening)<1.e-9
    save('phaseop_check',rows)
if __name__=='__main__':check()
