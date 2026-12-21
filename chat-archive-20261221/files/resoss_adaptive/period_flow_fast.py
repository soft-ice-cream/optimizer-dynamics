"""Direct force projection and frozen-Jacobian corrections at nonzero coupling.

The fibre includes *both* thermal and standardized sensor coordinates.
All optional search directions are functions only of the fixed conditioning
variables. Their fibre divergence is consequently zero. No neural model,
training set or approximation of the path likelihood is needed.
"""
from common import np
from numba import njit
from period_core import S,TAU,physical
import period_flow_kernel as pf
import period_shift as ps

@njit
def _project(v,g,b,sig,C,co,si,cache,innov):
    """Overwrite v by Pi v. Thermal rows come first, then sensor rows."""
    K=co.shape[0];offset=2*K*S
    for l in range(2):
        x=p=0.
        for k in range(K):
            pos=offset+4*k+2*l
            r=sig[l]*v[pos];t=sig[l]*v[pos+1]
            for j in range(S):
                s=si[k,l,j];c=co[k,l,j]
                r+=C[l,0,j]*x;t+=C[l,1,j]*x
                z=g[l]*p+b[l]*v[2*(k*S+j)+l]
                x,p=c*x+s*z,c*z-s*x
            h=cache[k,l]
            innov[k,0]=h[4]*r+h[5]*t;innov[k,1]=h[5]*r+h[6]*t
            x-=h[0]*r+h[1]*t;p-=h[2]*r+h[3]*t
        x=p=0.
        for k in range(K-1,-1,-1):
            h=cache[k,l]
            r=innov[k,0]-h[0]*x-h[2]*p;t=innov[k,1]-h[1]*x-h[3]*p
            pos=offset+4*k+2*l
            v[pos]-=sig[l]*r;v[pos+1]-=sig[l]*t
            for j in range(S-1,-1,-1):
                c=co[k,l,j];s=si[k,l,j]
                z=s*x+c*p
                v[2*(k*S+j)+l]-=b[l]*z
                x,p=c*x-s*p+C[l,0,j]*r+C[l,1,j]*t,g[l]*z

@njit
def _apply(v,out,G,t,g,b,co,si):
    """Apply B=I-theta*G*Q, where G is the pointwise force derivative."""
    x=p=y=r=0.
    K=co.shape[0]
    for k in range(K):
        for j in range(S):
            h=k*S+j
            a=v[2*h];z=v[2*h+1]
            out[2*h]=a-t*(G[h,0]*x+G[h,1]*y)
            out[2*h+1]=z-t*G[h,2]*x
            c=co[k,0,j];s=si[k,0,j]
            w=g[0]*p+b[0]*a
            x,p=c*x+s*w,c*w-s*x
            c=co[k,1,j];s=si[k,1,j]
            w=g[1]*r+b[1]*z
            y,r=c*y+s*w,c*w-s*y
    for j in range(2*K*S,len(v)):out[j]=v[j]

@njit
def _adjoint(v,out,G,t,g,b,co,si):
    """Apply B.T with the physical thermal inputs and sensor rows."""
    x=p=y=r=0.
    K=co.shape[0]
    for k in range(K-1,-1,-1):
        for j in range(S-1,-1,-1):
            h=k*S+j
            a=v[2*h];z=v[2*h+1]
            c=co[k,0,j];s=si[k,0,j]
            w=s*x+c*p
            out[2*h]=a-t*b[0]*w
            x,p=c*x-s*p+G[h,0]*a+G[h,2]*z,g[0]*w
            c=co[k,1,j];s=si[k,1,j]
            w=s*y+c*r
            out[2*h+1]=z-t*b[1]*w
            y,r=c*y-s*r+G[h,1]*a,g[1]*w
    for j in range(2*K*S,len(v)):out[j]=v[j]

@njit
def _dot(x,y):
    s=0.
    for i in range(len(x)):s+=x[i]*y[i]
    return s

@njit
def _terms(m,x,y,var,a,b):
    # Local values and their derivatives. For predicted q, take the exact
    # conditional expectation under the empty Gaussian, using var(q1).
    if m==1:return a*y,b*x,0.,a,b
    if m==2:return a*x*y,b*(x*x+var),a*y,a*x,2*b*x
    xx=x*x+var
    return a*xx*y,b*x*(xx+2.*var),2.*a*x*y,a*xx,3.*b*xx

@njit
def _all(m,h,theta,sig,xi,eta,q,qhat,varq,covqu,qdot,udot,g,b,C,co,si,cache,steps):
    n,K=xi.shape[:2]
    dim=2*K*(S+2)
    out=np.empty((n,3+steps))
    w=np.empty(dim);noise=np.empty(dim);v=np.empty(dim)
    G=np.empty((K*S,3));F=np.empty_like(G)
    innov=np.empty((K,2))
    residual=np.empty(dim);grad=np.empty(dim);search=np.empty(dim)
    for i in range(n):
        t=theta[i]
        a=-m*h*g[i,0]/b[i,0];d=-h*g[i,1]/b[i,1]
        tr=phi=raw=0.
        for k in range(K):
            for j in range(S):
                pos=k*S+j
                u=xi[i,k,0,j];z=xi[i,k,1,j]
                noise[2*pos]=u;noise[2*pos+1]=z
                half=.5 if pos==0 else 1.
                x=q[i,k,0,j];y=q[i,k,1,j]
                d0,d1,dx,dy,dz=_terms(m,x,y,0.,a*half,d*half)
                G[pos,0]=dx;G[pos,1]=dy;G[pos,2]=dz
                w[2*pos]=d0;w[2*pos+1]=d1
                raw+=d0*u+d1*z
                tr+=dx*covqu[i,k,0,j]
                phi+=(u*dx+z*dz)*qdot[i,k,0,j]+u*dy*qdot[i,k,1,j]
                phi+=d0*udot[i,k,0,j]+d1*udot[i,k,1,j]
                if steps>0:
                    x=qhat[i,k,0,j];y=qhat[i,k,1,j]
                    d0,d1,dx,dy,dz=_terms(m,x,y,varq[i,k,0,j],a*half,d*half)
                    residual[2*pos]=d0;residual[2*pos+1]=d1
                    F[pos,0]=dx;F[pos,1]=dy;F[pos,2]=dz
            for l in range(2):
                pos=2*K*S+4*k+2*l
                noise[pos]=eta[i,k,l,0];noise[pos+1]=eta[i,k,l,1]
                w[pos]=0.;w[pos+1]=0.
                residual[pos]=0.;residual[pos+1]=0.
        _project(w,g[i],b[i],sig[i],C,co[i],si[i],cache[i],innov)
        _apply(w,v,G,t,g[i],b[i],co[i],si[i])
        heat=raw-_dot(noise,v)+tr
        out[i,0]=raw;out[i,1]=heat;out[i,2]=t*phi
        if steps==0:continue
        # Frozen Jacobian. Minimize ||r-B W|| over W in ker A with initial
        # W0=Pi r. Only the correction relative to W0 is applied to Pi d.
        for j in range(dim):w[j]=residual[j];search[j]=0.
        _project(w,g[i],b[i],sig[i],C,co[i],si[i],cache[i],innov)
        _apply(w,v,F,t,g[i],b[i],co[i],si[i])
        for j in range(dim):residual[j]-=v[j]
        prev=0.;delta=0.
        for step in range(steps):
            _adjoint(residual,grad,F,t,g[i],b[i],co[i],si[i])
            _project(grad,g[i],b[i],sig[i],C,co[i],si[i],cache[i],innov)
            gg=_dot(grad,grad)
            if gg<1.e-23:
                for j in range(step,steps):out[i,3+j]=delta
                break
            beta=gg/prev if step>0 else 0.
            for j in range(dim):search[j]=grad[j]+beta*search[j]
            prev=gg
            _apply(search,v,F,t,g[i],b[i],co[i],si[i])
            alpha=gg/_dot(v,v)
            for j in range(dim):residual[j]-=alpha*v[j]
            _apply(search,v,G,t,g[i],b[i],co[i],si[i])
            delta-=alpha*_dot(noise,v)
            out[i,3+step]=delta
    return out

def components(data,m,theta,f,vel,tau=TAU,steps=0):
    """Return raw, direct, clock correction and cumulative CG adjustments [n,steps].

    f must be the matched fields(data,m,theta,vel,tau). CG increments depend
    only on Y,c and static parameters before taking the physical score.
    """
    t=np.array(np.broadcast_to(theta,(len(data[0]),)),dtype=float,copy=True)
    if m not in (1,2,3) or not np.isfinite(tau) or tau<=0 or not np.isfinite(t).all():
        raise ValueError('Expected finite theta, positive tau, m in {1,2,3}')
    if not isinstance(steps,(int,np.integer)) or steps<0:raise ValueError('Expected nonnegative CG steps')
    if f.q.shape!=data[7].shape or vel.shape!=f.q.shape:raise ValueError('Matched fields required')
    h=(float(tau)/f.q.shape[1])/S
    result=_all(int(m),h,t,data[6],data[7],f.eta,f.q,f.qhat,f.varq,f.covqu,f.qdot,f.udot,
                *f._cache,int(steps))
    if not np.isfinite(result).all():raise ArithmeticError('Nonfinite force correction')
    clock=ps.clock_stats(data,vel)[0]-f.ell-result[:,2]
    return result[:,0],result[:,1],clock,result[:,3:]

def basic(data,m,t,f,vel,tau=TAU):
    return components(data,m,t,f,vel,tau)[:3]

def labels(data,m,theta,tau=TAU,steps=0,velocity='smooth'):
    """Return (Y, dict). Optional keys cg1,cg1_clock,... include direct force."""
    t=np.array(np.broadcast_to(theta,(len(data[0]),)),dtype=float,copy=True)
    if velocity=='none':v=np.zeros_like(data[8])
    else:
        y=physical(data,m,tau,theta=t)[0]
        if velocity=='smooth':state=ps.smooth(data,y,tau)
        elif velocity=='lagged':state=ps.lagged(data,y,tau)
        elif velocity=='center':state=y
        else:raise ValueError('Unknown velocity')
        v=ps.direction(state,data,m,tau)
    f=pf.fields(data,m,t,v,tau)
    raw,heat,kappa,delta=components(data,m,t,f,v,tau,steps)
    out=dict(path=raw,force=heat,clock=raw+kappa,force_clock=heat+kappa)
    for j in range(steps):
        key='cg'+str(j+1)
        out[key]=heat+delta[:,j];out[key+'_clock']=out[key]+kappa
    return f.y,out
