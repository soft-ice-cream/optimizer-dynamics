"""An affine thermal response in a frame carried by the *common* clock.

Conditional on the clock the proxy is affine in the thermal innovations.
Its first two unconditional moments are analytic, even with unequal
frequencies, detuning, noncircular kicks and a finite number of substeps.
"""
from coframe_system import *
def outer(a,b):return a[...,None]*b[...,None,:]
def real_moment(H,J):
    """H_ij = E z_i conj(z_j), J_ij = E z_i z_j."""
    r=np.empty((*H.shape[:-2],4,4))
    r[...,::2,::2]=.5*(H.real+J.real)
    r[...,1::2,1::2]=.5*(H.real-J.real)
    r[...,::2,1::2]=.5*(J.imag-H.imag)
    r[...,1::2,::2]=.5*(J.imag+H.imag)
    return .5*(r+r.swapaxes(-1,-2))
def complex_moment(r):
    a=r[...,::2,::2];b=r[...,::2,1::2]
    c=r[...,1::2,::2];d=r[...,1::2,1::2]
    return a+d+1j*(c-b),a-d+1j*(b+c)
def asreal(A,B):
    r=np.empty((*A.shape[:-2],4,4))
    r[...,::2,::2]=A.real+B.real
    r[...,::2,1::2]=B.imag-A.imag
    r[...,1::2,::2]=A.imag+B.imag
    r[...,1::2,1::2]=A.real-B.real
    return r

def chi(d,alpha):
    return np.exp(-.5*d.nu**2*d.tau*np.asarray(alpha)**2)
@lru_cache(None)
def side(d,alpha,exact=True):
    """D_l is the conjugated impulse variance. B_l is the raw second moment
    multiplied by the terminal clock harmonic, averaged over the same clock."""
    b=d.factors[1]
    D=.5*S*b*b
    if not exact:
        return D,np.zeros((d.K,2),complex)
    beta=-2.*d.freq[None,None,:]
    idx=np.arange(S)[None,:,None]
    t=d.h*(idx+S*np.arange(d.K)[:,None,None])
    decay=-.5*d.nu**2*((alpha+beta)**2*t+alpha**2*np.maximum(0.,d.tau-t))
    B=-.5*(np.exp(decay+1j*beta*idx*2.*np.pi/S).sum(1))*b*b
    return D,B

def impulse_map(P,Q,mid=.5):
    """Real-linear derivative from the j-th aligned thermal impulse to the end."""
    n,K=P.shape[:2]
    a=np.broadcast_to(np.eye(2,dtype=complex),(n,2,2)).copy()
    b=np.zeros_like(a)
    A=np.empty_like(P);B=np.empty_like(Q)
    for k in range(K-1,-1,-1):
        u=a@P[:,k]+b@Q[:,k].conj()
        v=a@Q[:,k]+b@P[:,k].conj()
        A[:,k]=(1.-mid)*a+mid*u
        B[:,k]=(1.-mid)*b+mid*v
        a,b=u,v
    return A,B

def moments(last,A,B,d,exact=True):
    """Output mean and raw second moment in real [x1,y1,x2,y2] coordinates."""
    n=len(A)
    H=np.empty((n,2,2),complex);J=np.empty_like(H)
    f=d.freq
    for i,j in ((0,0),(0,1),(1,1)):
        a=A[:,:,i,:];b=B[:,:,i,:]
        for plus in (0,1):
            if plus:c=B[:,:,j,:];u=A[:,:,j,:];t=last[:,j];w=f[i]+f[j]
            else:c=A[:,:,j,:].conj();u=B[:,:,j,:].conj();t=last[:,j].conj();w=f[i]-f[j]
            # product (a H + b H*) (u H + c H*)
            D,E=side(d,w,exact)
            v=chi(d,w)*(last[:,i]*t+np.einsum('nkl,l->n',a*c+b*u,D))
            if exact:
                G=side(d,-w,True)[1].conj()
                v+=np.einsum('nkl,kl->n',a*u,E)+np.einsum('nkl,kl->n',b*c,G)
            if plus:
                J[:,i,j]=v;J[:,j,i]=v
            else:
                H[:,i,j]=v;H[:,j,i]=v.conj()
    x=stack(last*chi(d,f))
    return x,real_moment(H,J)
def prepare(z,t,d,kind=1,linear=True,local=True,mid=.5):
    pos,P,Q=trajectory(z,t,d,kind,local,linear)
    A,B=impulse_map(P,Q,mid)
    return dict(pos=pos,P=P,Q=Q,A=A,B=B)
def predict(g,d,actual=True):
    return moments(g['pos'][:,-1],g['A'],g['B'],d,actual)
def measured(q,g,d,mode='exact'):
    if mode=='exact':f=q['heat']
    elif mode=='static':f=q['static']
    elif mode=='start':
        angle=np.column_stack([np.zeros(len(q['end'])),q['phi'][:,:-1]])
        f=q['static']*phasor(-angle[:,:,None]*d.freq)
    else:raise ValueError(mode)
    p=lambda A,h:np.einsum('nkij,nkj->ni',A,h)
    pred=g['pos'][:,-1]+p(g['A'],f)+p(g['B'],f.conj())
    return stack(phasor(q['phi'][:,-1,None]*d.freq)*pred)
def apply(q,g,d,mode='exact'):
    return measured(q,g,d,mode),*predict(g,d,mode=='exact')

def laboratory(q,g,d,mode='exact',mid=.5):
    # Linearize at the same deterministic reference orbit, but keep the
    # perturbation measured in the lab frame as the common phase drifts.
    if mode not in ('start','exact'):raise ValueError(mode)
    pos=g['pos']
    P=g['P'];Q=g['Q']
    n,K=pos.shape[0],d.K
    a=asreal(P,Q)
    flat=stack(pos)
    x=flat[:,0];mean=x.copy();cov=np.zeros((n,4,4))
    f=d.freq
    one=replace(d,tau=d.tau/d.K,K=1)
    cf=chi(one,f)
    plus=chi(one,f[:,None]+f[None])
    minus=chi(one,f[:,None]-f[None])
    # Current thermal impulses BEFORE the current terminal rotation.
    z=0.
    D=side(d,0,False)[0]
    H=np.diag(D.astype(complex))
    J=np.diag(side(one,0.,mode=='exact')[1][0])
    # Before rotation, start-referenced angular noise at a microstep and the
    # terminal angle are dependent. The following update accounts for it.
    coeff=np.zeros((2,2,2,4),complex)
    for i in range(2):
        for j in range(2):
            for v,w in enumerate((f[i]-f[j],f[i]+f[j])):
                coeff[i,j,v,:2]=side(one,w,mode=='exact')[1][0]
                coeff[i,j,v,2:]=side(one,-w,mode=='exact')[1][0].conj()
    for k in range(K):
        A=a[:,k]
        U=(1.-mid)*np.eye(2)+mid*P[:,k];V=mid*Q[:,k]
        e=flat[:,k+1]-(A@flat[:,k,:,None])[:,:,0]
        u=(A@mean[:,:,None])[:,:,0]+e
        v=A@cov@A.swapaxes(-1,-2)+outer(u,u)
        phi=q['phi'][:,k];prev=q['phi'][:,k-1]if k else np.zeros(n)
        noise=q['heat'][:,k]*phasor(prev[:,None]*f) if mode=='exact' else q['static'][:,k]
        shift=phasor((phi-prev)[:,None]*f)
        v0=(U@noise[:,:,None]+V@noise.conj()[:,:,None])[:,:,0]
        x=stack(shift*(unstack((A@x[:,:,None])[:,:,0]+e)+v0))
        h,jj=complex_moment(v)
        h=h*minus;jj=jj*plus
        for i in range(2):
            for j in range(2):
                p=U[:,i];r=V[:,i]
                for l in range(2):
                    if l:y=U[:,j];b=V[:,j];scale=plus[i,j]
                    else:y=V[:,j].conj();b=U[:,j].conj();scale=minus[i,j]
                    vv=coeff[i,j,l]
                    val=np.sum((p*b+r*y)*(D*scale)+p*y*vv[:2]+r*b*vv[2:],axis=1)
                    if l:jj[:,i,j]+=val
                    else:h[:,i,j]+=val
        mean=stack(unstack(u)*cf)
        moment=real_moment(h,jj)
        cov=moment-outer(mean,mean)
    return x,mean,moment

def whiten(A,m,r):
    return np.linalg.solve(A,(r-m)[:,:,None])[:,:,0]
def normalize(m,r,mu,raw,mat):
    center=r-outer(m,mu)-outer(mu,m)+outer(mu,mu)
    inv=np.linalg.inv(mat)
    return whiten(mat,mu,m),inv@center@inv.swapaxes(-1,-2)
def residual(q,g,d,branch='rotor',mode='exact'):
    fn=laboratory if branch=='lab'else apply
    u,m,r=fn(q,g,d,mode)
    y=stack(q['end'])
    return m+(y-u),r+outer(y,y)-outer(u,u)
