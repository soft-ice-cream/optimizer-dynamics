"""Observation-only readout and a conditional weak-score control.
No raw simulation states enter the inference path working().
"""
from crossdyn_spec import *
from posterior_moments import polynomials,moments
from scipy.special import softmax
from functools import lru_cache

def gain_slope(radius):
    x=radius[...,None]**2
    v=np.cos(2.*np.pi*np.arange(S)/S)**2
    # A(r)+r A'(r), derivative of the mean radial rate r A(r).
    return (6.*x*v*v/(1.+.5*x*v)**2.5).mean(-1)

def working(y,law,tau=TAU,sd=SIGMA_DET,teacher=None):
    """Return Girsanov/GLS linear and quadratic terms. Optional static information
    is used only for teacher-side controls, never at evaluation.
    """
    if y.ndim!=2 or not np.iscomplexobj(y) or y.shape[1]<4 or not np.isfinite(y).all():
        raise ValueError('Expected finite complex demodulation data')
    a,b=LAW[law]
    n,k=y.shape
    eps=tau/k
    r=abs(y)
    dr2=np.diff(r,n=2,axis=1)
    sig2=(.015**2+.015*.135+.135**2)/3.
    if teacher is None:
        gamma=np.full(n,.12);heat=np.full(n,.12*.45)
        sig=np.clip(.25*sig2+.75*((dr2**2).mean(1)-eps*heat)/6.,.015**2,.135**2)
        delta=np.angle(y[:,1:]*y[:,:-1].conj())
        mid=.5*(r[:,1:]+r[:,:-1])
        rough=((delta*delta).mean(1)-(eps*heat+2.*sig)/np.maximum(.08,(mid**2).mean(1)))/eps
        clock2=np.clip(.4*(.22**2+.22*.85+.85**2)/3.+.6*1.5*rough,.22**2,.85**2)
        rr=r
        steps=k-1
    else:
        q,p,F,gamma,nu,sig0=teacher
        heat=F*gamma;clock2=nu**2;sig=sig0**2
        ext=np.column_stack([(q-1j*p)/np.sqrt(2.),y])
        rr=abs(ext)
        delta=np.angle(ext[:,1:]*ext[:,:-1].conj())
        steps=k
    mid=np.maximum(.15,.5*(rr[:,:-1]+rr[:,1:]))
    dyn=gain(mid**2)
    eye=np.eye(steps);near=np.eye(steps,k=1)+np.eye(steps,k=-1)
    W=2.*eye/3.+near/6.;V=2.*eye-near
    h=np.full(steps,eps)
    if teacher is not None:
        h[0]*=.5;W[0,0]=1./3.;V[0,0]=1.
    den=eps*heat[:,None,None]*W+sig[:,None,None]*V
    drift=h*mid
    outer=lambda t:t[...,None]*t[:,None,:]
    tang=den+eps*clock2[:,None,None]*outer(mid)*W+sd**2*outer(drift)
    xa=np.diff(rr,axis=1)+h*(gamma[:,None]*mid-.5*heat[:,None]/mid)
    xp=mid*delta
    design=dyn*drift
    def stat(C,u):
        z=np.linalg.solve(C,design[...,None])[...,0]
        return (z*u).sum(-1),(z*design).sum(-1)
    sr,hr=stat(den,xa)
    st,ht=stat(tang,xp)
    jac=.5*(gain_slope(mid)*h).sum(-1)
    sr=-sr
    score=a*st+b*(sr+jac)
    fisher=a*a*ht+b*b*hr
    if teacher is not None:
        v=mid**2/(heat[:,None]+clock2[:,None]*mid**2)
        info=a*a*((h*dyn**2*v).sum(1)-sd**2*(h*dyn*v).sum(1)**2/(1.+sd**2*(h*v).sum(1)))
        thermal=(h*mid**2*dyn**2/heat[:,None]).sum(1)
        info+=b*b*thermal
        # No sensor or fixed-parameter prior is allowed in the student.
        return np.column_stack([score,fisher,info,thermal*(a*a+b*b)])
    feat=np.column_stack([score,fisher,sr,hr,st,ht,jac,sig,clock2,r[:,0],r[:,-1],
                         r.mean(1),r.std(1),delta.sum(1),(delta*delta).mean(1),
                         (xa*xa).mean(1),np.mean(delta*xa,1),dyn.mean(1)])
    return feat

@lru_cache(None)
def weak_grid(k,n):
    x,w=np.polynomial.legendre.leggauss(n)
    P,Q=polynomials(x,k)
    dP=np.stack([np.polynomial.legendre.Legendre.basis(i).deriv()(x) for i in range(1,k+1)],1)
    def mult(a,b):
        return (a[:,:,None]*b[:,None,:]).reshape(n,k*k)
    return x,np.log(w*.5),mult(P,P),mult(Q,Q),mult(dP,Q)

def conditional_basis(sh,total,order=6,amp=AMP,nodes=48):
    """Frozen conditional Galerkin weights. sh and total may depend on
    observed Y and independent teacher auxiliaries; they may never see theta.
    """
    points,w,PP,QQ,dPQ=weak_grid(order,nodes)
    e=amp*points
    coef=softmax(sh[:,0,None]*e-.5*sh[:,1,None]*e*e+w,axis=-1)
    out=lambda x:(coef@x).reshape(-1,order,order)
    G=out(PP)+np.asarray(total)[:,None,None]*(amp**2)*out(QQ)
    D=out(dPQ)
    return D,G

def conditional(t,ell,sh,total,degree=2,order=6,amp=AMP,nodes=48):
    if order<degree:raise ValueError('Require order >= degree')
    D,G=conditional_basis(sh,total,order,amp,nodes)
    P,Q=polynomials(t,order)
    rhs=Q*(amp*ell)[:,None]-P
    c=np.linalg.solve(G,rhs[...,None])
    target=P+(D@c)[...,0]
    return target[:,:degree]

def integrated(data,label='joint',degree=2,order=6,amp=AMP,nodes=64):
    """Exact fixed-chart disintegration, evaluated by Gauss-Legendre quadrature."""
    cond=data['conditioning']
    total=np.maximum(cond[:,1],cond[:,2])
    D,G=conditional_basis(cond[:,:2],total,order,amp)
    t,w=np.polynomial.legendre.leggauss(nodes)
    theta=amp*t
    P,Q=polynomials(t,order)
    H,M=data['chart'].T
    posterior=softmax(np.log(w)+theta*(H[:,None]-.5*theta*M[:,None]),axis=1)
    direct=posterior@P
    if label is None:return direct[:,:degree]
    a,b,c=data['coef_'+label].T
    ell=a[:,None]+theta*(b[:,None]+theta*c[:,None])
    rhs=(posterior*ell)@(amp*Q)-direct
    coef=np.linalg.solve(G,rhs[...,None])
    return (direct+(D@coef)[...,0])[:,:degree]

def target(data,key,degree=2):
    t=data['theta']/AMP
    if not key:return polynomials(t,degree)[0]
    if key=='latent':return integrated(data,None,degree=degree)
    label,kind=key.split('/')
    if kind=='int':return integrated(data,label,degree=degree)
    score=data[label]/data['jac']
    cond=data['conditioning']
    if kind=='prior':
        return moments(t,score,data['energy'],AMP,degree)
    if kind=='global':
        from posterior_gate import cross_mean
        return moments(t,score,cross_mean(score*score),AMP,degree)
    if kind=='weak':
        # Prior vertical curvature uses the static and dynamic nuisance penalty.
        return conditional(t,score,cond[:,:2],np.maximum(cond[:,1],cond[:,2]),degree)
    if kind=='sensor':
        return conditional(t,score,cond[:,:2],cond[:,1],degree)
    if kind=='fit':
        from posterior_gate import cross_mean
        residual=score-cond[:,0]+data['theta']*cond[:,1]
        # Assign the mean squared residual in proportion to the working information.
        prop=cond[:,2]+.02
        estimate=cross_mean(residual**2)/cross_mean(prop)
        return conditional(t,score,cond[:,:2],cond[:,1]+estimate*prop,degree)
    raise ValueError(key)

def validate():
    rows=[]
    for k in (2,4,6):
        t,w=np.polynomial.legendre.leggauss(120)
        for S1,H1 in ((-.8,1.1),(-2.,7.),(4.,1.),(.35,2.)):
            actual=softmax(S1*t-.5*H1*t*t+np.log(w))
            score=S1-H1*t
            P=polynomials(t,k)[0]
            for s,h,T in ((S1,H1,H1),(.8,.3,2.),(0.,0.,.9)):
                info=np.tile([s,h],(len(t),1))
                out=conditional(t,score,info,np.full(len(t),T),k,order=6)
                diff=abs(actual@(P-out)).max()
                if diff>1.e-10:raise ArithmeticError('Weak label bias')
                if s==h==0.:
                    base=moments(t,score,T,1.,k)
                    assert np.max(abs(base-out))<1.e-9
                rows.append(dict(degree=k,s=S1,h=H1,assumed_s=s,assumed_h=h,total=T,err=diff,
                                 initial=np.sum(actual@P**2-(actual@P)**2),
                                 final=np.sum(actual@out**2-(actual@out)**2)))
    save('crossdyn_conditional_check',rows)
    print('Max moment bias',max(u['err'] for u in rows))
if __name__=='__main__':validate()
