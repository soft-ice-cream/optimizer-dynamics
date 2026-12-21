"""Fast two-gain heat/clock score plus shared initial-state response.

The field contracts the same way as duoinit_core.contract. The key 'minimum'
is kept for interface compatibility and is the unshifted heat-clock score
specified by mode, not the exact all-source tangent projection. The _mode and
_all kernels extend duo_physics by retaining the endpoint adjoints.
"""
from common import np
from numba import njit
from math import exp,sqrt
from duo_physics import _path,velocity
from period_flow_fast_bounded import _phi,_pull,_observe,_back
from period_core import S,TAU,draws,quadrature
from period_shift import mask
from duoinit_core import initial_fields,contract
from duoinit_fastlaw import static_law
from efficiency_audit_tail import zero_tail
@njit
def _mode(q,p,g,b,sig,scale,l,C,work,y,t,coeff,buf,up):
    # Per microstep: cos, sin, q+, p+, d, adj, diag(force derivative),
    # t*d+Q.T adj (later its projection), and the two likelihood adjoints.
    K=work.shape[0]
    z=np.zeros(14);z[0]=q;z[1]=p
    for k in range(K):
        for j in range(S):
            u=work[k,j]
            _phi(z,u[0],u[1],g,C[0,j],C[1,j],b*b)
            x=buf[k,j]
            x[0]=z[0];x[1]=z[1]
            for a in range(2,9):x[a]=z[a+2]
        _observe(z,y[k,l],sig,up[k])
    z.fill(0.)
    a=p=heat=0.
    for k in range(K-1,-1,-1):
        _back(z,up[k])
        term=0.
        for j in range(S-1,-1,-1):
            u=work[k,j];c=u[0];s=u[1]
            x=buf[k,j]
            # x[2:] stores the leading two rows of posterior-free P+.
            xx=x[2];xy=x[3];yy=x[4];xu=x[5];yu=x[6];xv=x[7];yv=x[8]
            P0=c*xx-s*xy;P1=c*xy-s*yy;P2=c*xu-s*yu;P3=c*xv-s*yv
            A=z[4]*P0+z[5]*P1+z[7]*P2+z[9]*P3
            B=z[5]*P0+z[6]*P1+z[8]*P2+z[10]*P3
            cv=-b*(s*A+c*B)
            r=z[0];h=z[1]
            heat+=u[4]*b*(s*r+c*h)+u[6]*cv
            u[8]=r;u[9]=h
            # Angular derivative ell = r.T J (mean+P r) - trace(N J P).
            mq=x[0]+xx*r+xy*h+xu*z[2]+xv*z[3]
            mp=x[1]+xy*r+yy*h+yu*z[2]+yv*z[3]
            tr=(z[4]-z[6])*xy+z[5]*(yy-xx)+z[7]*yu-z[8]*xu+z[9]*yv-z[10]*xv
            term+=tr-r*mp+h*mq-(a*u[3]-p*u[2])
            # z_force = t*d + Q.T adj
            value=s*a+c*p
            u[7]=t*u[4]+b*value
            a,p=c*a-s*p+u[5],g*value
            _pull(z,c,s,g,C[0,j],C[1,j],True)
        coeff[k,l]=term
    # The first reverse pass already supplies the Gaussian readout
    # derivative wrt the initial q,p and the full force-likelihood adjoint.
    first_q=z[0]+a
    first_p=z[1]+p
    # Predict A z_force. The difference state absorbs Kalman predictions.
    x=p=0.
    for k in range(K):
        r=h=0.
        for j in range(S):
            u=work[k,j];c=u[0];s=u[1]
            r+=C[0,j]*x;h+=C[1,j]*x
            v=g*p+b*u[7]
            x,p=c*x+s*v,c*v-s*x
        z1=up[k]
        z1[7]=z1[4]*r+z1[5]*h;z1[8]=z1[5]*r+z1[6]*h
        x-=z1[0]*r+z1[1]*h;p-=z1[2]*r+z1[3]*h
    x=p=0.
    for k in range(K-1,-1,-1):
        z1=up[k]
        r=z1[7]-z1[0]*x-z1[2]*p;h=z1[8]-z1[1]*x-z1[3]*p
        term=0.
        for j in range(S-1,-1,-1):
            u=work[k,j];c=u[0];s=u[1]
            term+=x*u[3]-p*u[2]
            v=s*x+c*p
            u[7]-=b*v
            heat+=u[4]*(u[7]-t*u[4])
            x,p=c*x-s*p+C[0,j]*r+C[1,j]*h,g*v
        coeff[k,l]+=term
    # Remove the part of the force adjoint in the observed subspace.
    # No extra sweep is needed for the two initial derivatives.
    initial_q=first_q-x
    initial_p=first_p-p
    # u[7] is now the thermal part of w=Pi z_force.
    x=p=0.
    for k in range(K):
        term=0.
        for j in range(S):
            u=work[k,j];c=u[0];s=u[1]
            v=g*p+b*u[7]
            x,p=c*x+s*v,c*v-s*x
            term+=u[8]*p-u[9]*x
        coeff[k,l]=scale*(coeff[k,l]-term)
    return heat,initial_q,initial_p

@njit
def _all(q0,p0,F,gam,det,nu,sig,xi,clock,err,m,tau,t,C,shared):
    n,K=clock.shape[:2];h=tau/(K*S)
    raw=np.zeros((n,2));heat=np.zeros((n,2));en=np.zeros((n,2));peak=np.empty(n)
    y=np.empty((n,K,2),np.complex128);coef=np.zeros((n,K,2))
    init=np.zeros((n,4))
    work=np.empty((2,K,S,10));buf=np.empty((K,S,9));up=np.empty((K,9))
    g=np.empty(2);b=np.empty(2)
    for i in range(n):
        for l in range(2):
            g[l]=exp(-2*gam[i,l]*h);b[l]=sqrt(F[i,l]*(1.-g[l]*g[l]))
            if not b[l]>0.:raise ArithmeticError('Vanishing thermal noise')
        peak[i]=_path(q0[i],p0[i],g,b,det[i],nu[i],sig[i],xi[i],clock[i],err[i],
                             m,h,t[i],C,y[i],work,raw[i],en[i])
        for l in range(2):
            heat[i,l],init[i,2*l],init[i,2*l+1]=_mode(q0[i,l],p0[i,l],g[l],b[l],sig[i,l],sqrt(h)*nu[i,l],l,C[l],
                         work[l],y[i],t[i,l],coef[i],buf,up)
            if l==0 or not shared[i]:
                for k in range(K):
                    a=0.
                    for j in range(S):a+=clock[i,k,l,j]
                    coef[i,k,l]+=a
    return y,raw,heat,coef,peak,en,init


def clock_contractions(data,m,tau,coeff,vel,pair):
    """Clock-control contractions for fixed-gain and initial response directions."""
    q,p,F,gam,det,nu,sig=data[:7]
    n,K=coeff.shape[:2]
    eps=tau/K
    x=(q-1j*p)/np.sqrt(2.)
    radius=abs(x)
    e=x/radius
    cospsi=(e[:,1]*e[:,0].conj()**m).real
    tangent=2.**(-.5*(m+1))*cospsi[:,None]*np.column_stack([
        m*radius[:,0]**(m-1)*radius[:,1],radius[:,0]**m])
    a=radius*nu/sig
    rates=F*gam/sig**2+a*a
    C=rates[:,:,None]*np.eye(2)
    C[:,0,1]=C[:,1,0]=pair*a[:,0]*a[:,1]
    rho,U=np.linalg.eigh(C)
    if not np.all(rho>0.):raise ArithmeticError("Nonpositive angular diffusivity")
    # Common clocks have one basis. Each of its two prior contributions
    # enters once, hence sum the two likelihood derivatives before rotation.
    c=coeff.copy()
    c[pair]=c[pair].sum(axis=2,keepdims=True)
    projection=np.sqrt(eps/S)*(c*a[:,None,:])@U
    time=np.arange(K)[None,:,None]
    step=2.*np.arcsinh(.5*np.sqrt(eps*rho))[:,None,:]
    anchor=(np.exp(-(time+1.)*step)*(-np.expm1(-2.*(K-time)*step))/
            ((-np.expm1(-step))*(1.+np.exp(-(2*K+1)*step))))
    def project(w):
        return np.einsum('nij,nj->ni',U,(projection*w).sum(axis=1))/sig
    # This is d/d(initial tangential displacement) of the optimal frozen
    # whitened clock response, contracted with the actual zero-mean controls.
    alpha=project(anchor)
    init=np.empty((n,4))
    init[:,0::2]=-alpha*e.imag/np.sqrt(2.)
    init[:,1::2]=-alpha*e.real/np.sqrt(2.)
    def taper(d):
        return np.expm1((time-K)*d)*np.expm1(-(time+K+1.)*d)/(1.+np.exp(-(2*K+1.)*d))
    # Preserve the measured residual direction, taper its high-frequency
    # error and set the constant part by the complete frozen 2x2 solve.
    rates[pair]=rates[pair].mean(1,keepdims=True)
    clock_taper=taper(2.*np.arcsinh(.5*np.sqrt(eps*rates))[:,None,:])
    local=np.einsum('nkl,nkl,nkli->ni',coeff,clock_taper,vel)
    correction=project(taper(step)/rho[:,None,:])
    base=np.einsum('nij,nj->ni',U,np.einsum('nij,ni->nj',U,a)/rho)/sig
    fixed=local+correction*tangent-np.sqrt(eps/S)*(c*clock_taper).sum(1)*base*tangent
    # A midpoint sample has half a period less intercept response.
    centered=fixed-.5*eps*alpha*tangent
    return fixed,centered,init

def labels(data,m,t,tau=TAU,*,blind=True,mode='centered',width=1.,scale=1.,details=False,include_reduced=True):
    """Compatible unshifted score and initial derivative in physical q,p coordinates.

    blind integrates invisible last innovations as in duo_physics. The keys
    joint and centered use distinct frozen boundary conventions. Clock and
    heat scores are conditionally unbiased for each fixed initial condition.
    """
    if len(data)!=10 or m not in (1,2,3) or tau<=0. or not np.isfinite(tau):
        raise ValueError('Bad two-gain design.')
    if mode not in ('fc','heat','joint','centered'):raise ValueError('Unknown clock mode.')
    if blind:data=zero_tail(data)
    n,K=data[7].shape[:2]
    t=np.broadcast_to(np.asarray(t,dtype=float),(n,2)).copy()
    if not np.isfinite(t).all()or not np.isfinite(scale)or n<1 or K<2:
        raise ValueError('Need finite gains and at least two periods.')
    shapes=[(n,2)]*7+[(n,K,2,S)]*2+[(n,K,2,2)]
    if any(a.shape!=z or not np.isfinite(a).all()for a,z in zip(data,shapes)):
        raise ValueError('Invalid physical inputs')
    if any(np.min(data[k])<=0. for k in (2,3,6)):
        raise ValueError('Positive thermal and sensor scales required.')
    pair=mask(data)
    y,raw,heat,c,peak,energy,init=_all(*data,m,tau,t,quadrature(m),pair)
    vel=velocity(data,m,y,tau)
    fixed,centered,extra=clock_contractions(data,m,tau,c,vel,pair)
    fc=heat+np.einsum('nkl,nkli->ni',c,vel)
    out=dict(path=raw,heat=heat,fc=fc,energy=energy,peak=peak,joint=heat+fixed,centered=heat+centered)
    out['minimum']=out[mode]
    init_new=init+extra if mode!='heat'else init
    out['initial_qp']=init_new
    if details:out.update(initial_no_clock=init,initial_clock=extra,clock_basis=c)
    if include_reduced:
        v,div=initial_fields(data,m,tau,shared=pair,width=width)
        change=contract(init_new,v,div)
        out['reduced']=out['minimum']+scale*change
        if details:out.update(field=v,div=div,change=change)
    if not np.isfinite(y).all()or not all(np.isfinite(q).all()for q in out.values()):
        raise ArithmeticError('Nonfinite heat-clock label')
    return y,out
