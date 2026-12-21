"""Initial-condition integration with full-window rather than frozen heat correction."""
from origin import *
from period_flow_fast_bounded import parts,_phi,_pull,_observe,_back
from counterexample_joint import coefficients
from period_tangent_bound import resonant_speed
@njit
def _bridge(q0,p0,F,gam,det,nu,sig,xi,clock,err,m,tau,theta,C,v):
    # Shift the initial state by -v, choose the heat and readout noise with
    # least norm under the *null* dynamics to leave Y unchanged, then undo
    # the (strictly lower triangular) physical force in the heat coordinates.
    n,K=xi.shape[:2]
    h=tau/(K*S)
    out=np.zeros((n,3))
    store=np.zeros((K,S,2,4))
    up=np.zeros((K,2,9))
    a=np.empty(2);b=np.empty(2);x=np.empty(2);p=np.empty(2)
    z=np.empty((2,14))
    for i in range(n):
        z.fill(0.)
        for l in range(2):
            a[l]=exp(-2.*gam[i,l]*h)
            b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
            z[l,0]=-sqrt(2.)*v[i,l].real
            z[l,1]=sqrt(2.)*v[i,l].imag
            x[l]=q0[i,l];p[l]=p0[i,l]
        for k in range(K):
            for j in range(S):
                vals=derivatives(x[0],x[1],m)
                wh=h*(.5 if k==j==0 else 1.)
                u=xi[i,k,0,j]*a[0]/b[0]
                w=xi[i,k,1,j]*a[1]/b[1]
                store[k,j,0,3]=-wh*(u*vals[2]+w*vals[3])
                store[k,j,1,3]=-wh*(u*vals[3]+w*vals[4])
                for l in range(2):
                    pm=a[l]*(p[l]-wh*theta[i]*vals[l])+b[l]*xi[i,k,l,j]
                    angle=2.*pi*(1 if l==0 else m)/S+h*det[i,l]+sqrt(h)*nu[i,l]*clock[i,k,l,j]
                    c=cos(angle);s=sin(angle)
                    store[k,j,l,0]=c
                    store[k,j,l,1]=s
                    x[l],p[l]=c*x[l]+s*pm,c*pm-s*x[l]
                    _phi(z[l],c,s,a[l],C[l,0,j],C[l,1,j],b[l]**2)
            for l in range(2):
                _observe(z[l],0j,sig[i,l],up[k,l])
        z.fill(0.)
        for k in range(K-1,-1,-1):
            for l in range(2):
                _back(z[l],up[k,l])
                out[i,0]+=sig[i,l]*(z[l,2]*err[i,k,l,0]+z[l,3]*err[i,k,l,1])
            for j in range(S-1,-1,-1):
                for l in range(2):
                    c=store[k,j,l,0];s=store[k,j,l,1]
                    wt=b[l]*(s*z[l,0]+c*z[l,1])
                    out[i,1]+=wt*xi[i,k,l,j]
                    store[k,j,l,2]=wt
                    _pull(z[l],c,s,a[l],C[l,0,j],C[l,1,j],True)
        for l in range(2):
            x[l]=-sqrt(2.)*v[i,l].real
            p[l]=sqrt(2.)*v[i,l].imag
        for k in range(K):
            for j in range(S):
                for l in range(2):
                    c=store[k,j,l,0];s=store[k,j,l,1]
                    pm=a[l]*p[l]+b[l]*store[k,j,l,2]
                    out[i,2]+=theta[i]*x[l]*store[k,j,l,3]
                    x[l],p[l]=c*x[l]+s*pm,c*pm-s*x[l]
    return out
def shifted(data,m,t,tau,f):
    d=_bridge(*data,m,tau,t,quadrature(m),f['v'])
    return -f['div']-d[:,0]-d[:,1]+d[:,2]
def clock_controls(data,f,tau):
    K=data[7].shape[1]
    x=(data[0]-1j*data[1])/np.sqrt(2.)
    g=np.sqrt(tau/(K*S))*data[5][:,None,:]*(x[:,None,:].conj()*f['g']).imag
    both=mask(data)
    g[both]=g[both].sum(-1,keepdims=True)
    return g
def labels(data,m,theta,tau=TAU,scale=1.):
    t=np.broadcast_to(theta,(len(data[0]),)).astype(float).copy()
    y,raw,heat,c,_=parts(data,m,t,tau)
    f=fields(data,m,tau,'free',scale)
    b=fields(data,m,tau,'fixed')
    delta=shifted(data,m,t,tau,f)
    q=clock_controls(data,f,tau)
    v=coefficients(data,m,y,tau)
    r=q-clock_controls(data,b,tau)
    z=lambda w:np.einsum('nkl,nkl->n',c,w)
    joint=heat+z(v)
    fixed=heat+z(resonant_speed(data,m,y,tau))
    adj=joint+delta+z(r)
    d=dict(path=raw,heat=heat,fixed=fixed,joint=joint,origin=adj,frozen=heat+delta+z(q),
           sensor=heat+delta,naive=joint+delta,initial=delta,clock_delta=z(r))
    if not all(np.isfinite(v).all()for v in d.values()):raise ArithmeticError('Nonfinite shift')
    return y,d
