"""Independent basis traces, finite differences and Gaussian quadrature checks."""
from common import np,save
from coframe_system import unstack,stack,physical,draws,phasor,S,drift
from phaseop_tangent import _micro
from coframe_harmonic import _phase
from phaseop import clock_std
from gramaudit_phase_erm import setup,decode,features
from gramaudit_phase_micro import variations,zero_variation
from gramaudit_phase_slow import plan,one_step,samples,circular,second_moments,endpoint_features
from gramaudit_phase_angle import (geometric,polynomial,cubature,sample_angle,cubics,angle_control,
                                  angle_derivatives,evaluate_angle)
from numpy.polynomial.hermite_e import hermegauss

SEED=3187960000

def norm(x):
    return float(np.max(np.abs(x)))

def basis_average(meta,slow):
    # Build U=J xi and Q_i=xi^T A_i xi as exact polynomials without rec().
    d=meta['d']
    n=4*d.K
    J=np.zeros((4,n))
    B=np.zeros((4,n,n))
    R=np.linalg.cholesky(slow['R'])
    for k,(A,H)in enumerate(zip(slow['A'],slow['H'])):
        inc=np.zeros((4,n))
        inc[:,4*k:4*k+4]=R
        U=J+.5*inc
        J=A@U+.5*inc
        B=np.einsum('ij,jab->iab',A,B)+U.T@H@U
    J=slow['L']@J
    B=np.einsum('ij,jab->iab',meta['W'],B)
    V=B.reshape(4,-1)
    proj=np.eye(n)-J.T@J
    T=V-(J.T@(J@B@J.T)@J).reshape(4,-1)
    assert norm(J@proj)<1.e-9
    return max(norm(J@J.T-np.eye(4)),
               norm(np.trace(B,axis1=1,axis2=2)-slow['average']),
               norm(2.*V@V.T-slow['cov']),
               norm(2.*J@B@J.T-slow['mixed']),
               norm(2.*T@T.T-slow['residual']))

def basis_micro(meta,c):
    # Exact trace by direct variation of one impulse at a time.
    d=meta['d']
    n=2*d.K*S
    e=np.eye(n).reshape(n,d.K,2,S)
    r,u,v,w,P=variations(meta,e,c[:1].repeat(n,axis=0))
    return max(norm(u.T@u-P[0]),norm(v.sum(0)-w[0]))

def angular_gh(theta,meta,G,w):
    # Direct conditional 8-node Gauss-Hermite, exact up to degree 15.
    v,A=decode(theta,4)
    P=np.eye(4)+A
    b,M,a=geometric(meta)
    shift=G@P-v
    var=1./(1.+b@P@b)
    mu=var*(shift@b-w)
    x,l=hermegauss(8)
    acc=np.zeros(len(G))
    for t,mass in zip(x,l/np.sqrt(2.*np.pi)):
        delta=mu+np.sqrt(var)*t
        uv=G-delta[:,None]*b
        dv=(delta*delta)[:,None]*a-(G@M.T)*delta[:,None]
        acc+=mass*np.sum((uv@P-v)*dv,1)
    return acc

def exact_angular_score(meta,G,w):
    """First curvature term at the origin, differentiated by complex step."""
    p=14
    arr=np.zeros((len(G),p))
    for j in range(p):
        x=np.zeros(p,complex)
        x[j]=1.e-20j
        arr[:,j]=polynomial(x,meta,G,w).imag/1.e-20
    return arr

def check(K,scenario,seed):
    meta=setup(K,scenario)
    slow=plan(meta)
    d=meta['d']
    n=13
    z=meta['a']['z'].repeat(n,axis=0)
    t=meta['a']['t'].repeat(n,axis=0)
    rng=np.random.default_rng(seed+1000)
    e,c=draws(n,d,seed)
    y=physical(z,t,e,c,d)
    phase=_phase(c,d.nu*np.sqrt(d.h),d.m)[:,:,d.m:]
    G,Q=samples(meta,slow,y['heat'],phase)
    w=np.sum(c,axis=(1,2))/np.sqrt(K*S)
    heat=circular(y['heat'],phase,d)
    # Independent circularized covariance checked directly from columns.
    carrier=2.*np.pi/S*np.arange(S)
    angle=np.cumsum(c.reshape(n,-1),axis=1).reshape(c.shape)-c
    alpha=carrier+d.nu*np.sqrt(d.h)*angle
    carrier_error=0.
    for l,freq in enumerate(d.freq):
        a=alpha*freq
        M=np.stack([-np.sin(a),-np.cos(a)],axis=2)
        W=M@M.swapaxes(2,3)*2./S
        inputs=np.einsum('nkpq,nkq->nkp',M,e[:,:,l,:])*(d.factors[1][l]/np.sqrt(2.))
        x=np.linalg.solve(np.linalg.cholesky(W),inputs[...,None])[...,0]
        carrier_error=max(carrier_error,norm(x-heat[:,:,2*l:2*l+2]))
    # Midpoint perturbations including symmetric split injection.
    def flow(h):
        x=z.copy()
        for k in range(K):
            noise=.5*h*unstack(heat[:,k])
            x=x+noise
            step=d.tau/d.K
            v=drift(x,t,d,2)[0]
            x=x+step*drift(x+.5*step*v,t,d,2)[0]+noise
        return stack(x)
    def true(h):
        end=physical(z,t,e*h,c,d,False)['end']
        return stack(end*phasor(-d.freq*y['phi'][:,-1,None]))
    def diff(fn,h):
        p,q,r=fn(h),fn(-h),fn(0.)
        return (p-q)/(2.*h),(.5*(p+q)-r)/(h*h)
    def rich(fn,h):
        a,b=diff(fn,2.*h)
        p,q=diff(fn,h)
        return (4.*p-a)/3.,(4.*q-b)/3.
    g,q=rich(flow,.012)
    slow1=norm(g@slow['L'].T-G)
    slow2=norm(q@meta['W'].T-Q)
    r,u,v,B,P=variations(meta,e,c)
    u0,z0,P0=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
    g,q=rich(true,.012)
    micro1=max(norm(g-u),norm(r-z0),norm(u+z0-u0),norm(P-P0))
    micro2=norm(q-v)
    bias,C=zero_variation(meta)
    basis=basis_average(meta,slow)if K<=32 else 0.
    trace=basis_micro(meta,c)if K<=8 else 0.
    theta=rng.normal(size=14)
    theta*=.28/np.linalg.norm(theta)
    step=rng.normal(size=14)
    step/=np.linalg.norm(step)
    control=angle_control(meta,G,w)
    h=2.e-5
    value,grad,hess=evaluate_angle(theta,control)
    p,a,_=evaluate_angle(theta+h*step,control)
    q,b,_=evaluate_angle(theta-h*step,control)
    angle=max(norm(angular_gh(theta,meta,G,w)-polynomial(theta,meta,G,w)),
              norm(value-sample_angle(theta,meta,G,w).mean()),
              norm(step@grad-(p-q)/(2.*h)),
              norm(hess@step-(a-b)/(2.*h)))
    score=exact_angular_score(meta,*cubature()).mean(0)
    center=norm(score)
    if d.nu>0.:
        # Mean-loss derivative by direct complex step with non-constant shift.
        ca,cb=cubature()
        err=0.
        for k in range(len(grad)):
            a=theta.astype(complex)
            a[k]+=1.e-20j
            f=lambda X,w:polynomial(a,meta,X,w).mean().imag/1.e-20
            err=max(err,abs((f(ca,cb)-f(G,w))-grad[k]))
        angle=max(angle,err)
    z=dict(seed=seed,K=K,scenario=scenario,carrier=carrier_error,
           first_slow=slow1,second_slow=slow2,first_micro=micro1,second_micro=micro2,
           basis=basis,trace=trace,angular=angle,score=center,
           bias=norm(slow['average']-bias),physical_cov=norm(C-np.eye(4)),
           lower=slow['lower'],second_trace=np.trace(slow['cov']),peak=slow['peak'])
    print(z,flush=True)
    assert max(carrier_error,basis,trace,center)<1.e-9
    assert max(slow1,slow2,micro1,micro2,angle)<2.e-7
    return z

def run():
    rows=[]
    for i,K in enumerate((2,8,32,128)):
        for j,name in enumerate(('none','finite','strong')):
            rows.append(check(K,name,SEED+10*i+j))
    save('gramaudit_phase_order_check',rows)

if __name__=='__main__':run()
