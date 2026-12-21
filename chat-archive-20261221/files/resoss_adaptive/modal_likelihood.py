"""Project an increment likelihood onto the selected resonant harmonic.
This is exact for known linear contrast and Cartesian Gaussian errors.
The noisy nonlinear dynamics use a plug-in approximation to those contrasts.
"""
from modal import *
from functools import lru_cache
from scipy.special import i0e,i1e,ive
T=2.*np.eye(11)-np.eye(11,k=1)-np.eye(11,k=-1)
@lru_cache(None)
def nodes(m,eps,lam,count):
    if m==2:return np.array([PENDCOEF*.006*lam]),np.ones(1)
    x,w=np.polynomial.legendre.leggauss(count)
    return eps*lam*(.62+.34*x),.5*w
@lru_cache(None)
def times(eps):
    eig,U=np.linalg.eigh(T)
    return eig,U
def geometry(x,m,eps,method='mid',sigma='adapt',damp=.1375,bath=.465):
    # A trapezoidal increment residual in the frame of the nominal linear motion.
    y=.5*(x[:,1:]+x[:,:-1])
    err=np.diff(x,axis=1)+damp*eps*y
    if method=='mid':z=y
    elif method=='mean':z=np.broadcast_to(x.mean(1,keepdims=True),y.shape)
    elif method=='smooth':
        padded=np.pad(y,((0,0),(1,1),(0,0)),mode='edge')
        z=.25*(padded[:,2:]+padded[:,:-2])+.5*y
    elif method=='left':z=x[:,:-1]
    else:raise ValueError(method)
    a,b=z.transpose(2,0,1)
    d=.75j*(abs(z)**2+2*abs(z[:,:,::-1])**2)*z if m==3 else np.zeros_like(z)
    r=np.stack(force(a,b,m,1.),axis=-1)
    eig,U=times(eps)
    q=.1375*bath*eps
    sig=(.018**2+.018*.16+.16**2)/3.
    if sigma=='adapt':
        # Estimate high-frequency measurement variance, shrink towards the known population mean.
        s=((abs(np.diff(x,n=2,axis=1))**2).mean(1)*.5-2*q)/6.
        s=np.clip(.8*s+.2*sig,.018**2,.16**2)
    elif sigma=='fixed':s=np.full((len(x),2),sig)
    else:raise ValueError(sigma)
    prec=1./(q+s[:,None,:]*eig[None,:,None])
    def trans(v):return np.einsum('ntj,ti->nij',v,U)
    u=trans(err);v=trans(d);w=trans(r)
    rw=(u.conj()*w*prec).sum(1);dr=(v.conj()*w*prec).sum(1)
    W=rw[:,0]+rw[:,1].conj();H=dr[:,0]+dr[:,1].conj()
    D=(u.conj()*v*prec).real.sum((1,2))
    RR=(abs(w)**2*prec).sum((1,2));DD=(abs(v)**2*prec).sum((1,2))
    return W,H,D,RR,DD
def projection(terms,m,eps,lam,ell,points=12,temp=1.,secular=True):
    W,H,D,RR,DD=terms
    if not secular:H,D,DD=0.*H,0.*D,0.*DD
    k,b=nodes(m,eps,lam,points)
    Z=(W[:,None]-H[:,None]*k)*k/temp
    a=abs(Z)
    t=np.log(b)+(D[:,None]*k-.5*(RR+DD)[:,None]*k*k)/temp+a
    w=np.exp(t-t.max(1,keepdims=True))
    y=np.divide(Z,a,out=np.zeros_like(Z),where=a>0.)
    f=i1e(a) if ell==1 else ive(ell,a)
    num=(w*f*y**ell).sum(1)
    den=(w*i0e(a)).sum(1)
    return num/den
def result(x,m,eps,lam,ell,points=12,temp=1.,**kw):
    return projection(geometry(x,m,eps,**kw),m,eps,lam,ell,points,temp)
def check():
    g=np.random.default_rng(510000000)
    vals={}
    for m,ell in ((2,1),(2,2),(3,2)):
        case='pendulum' if m==2 else 'quartic'
        x=group(48,510000100,case,.06,1.)[:,0]
        terms=geometry(x,m,.06)
        W,H,D,RR,DD=terms
        v=projection(terms,m,.06,1.,ell)
        k,b=nodes(m,.06,1.,12)
        # Direct numerical integral of full four-component residuals with the branch signs.
        beta=2*np.pi*np.arange(128)/128
        a=.5*(x[:,1:]+x[:,:-1])
        e=np.diff(x,axis=1)+.1375*.06*a
        d=.75j*(abs(a)**2+2*abs(a[:,:,::-1])**2)*a if m==3 else np.zeros_like(a)
        r=np.stack(force(*a.transpose(2,0,1),m,1.),axis=-1)
        q=.1375*.465*.06
        s=(.018**2+.018*.16+.16**2)/3.
        S=np.clip(.8*((abs(np.diff(x,n=2,axis=1))**2).mean(1)*.5-2*q)/6.+.2*s,.018**2,.16**2)
        G=np.linalg.inv(np.eye(11)*q+S[:,:,None,None]*T)
        # Loop on k only for this independent check.
        A=[]
        for j,t in enumerate(k):
            for sign in ([1,-1] if ell==2 else [1]):
                a=e[:,None]-t*d[:,None]-sign*t*r[:,None]*np.exp(1j*beta[:,None,None]*DIR2)
                h=np.einsum('nbtj,njtu,nbuj->nb',a.conj(),G,a).real
                A.append(np.log(b[j])-.5*h)
        y=np.stack(A,2)
        u=np.exp(y-y.max((1,2),keepdims=True)).sum(2)
        ref=(u@np.exp(-1j*ell*beta))/u.sum(1)
        rot=np.exp(1j*g.normal(size=(len(x),1,2)))
        z=result(x*rot,m,.06,1.,ell)
        vals[f'direct_{m}_{ell}']=abs(ref-v).max()
        vals[f'law_{m}_{ell}']=abs(z-v*(rot[:,0,1]*rot[:,0,0].conj()**m)**ell).max()
    assert max(vals.values())<5.e-10
    print(vals);record('modal_likelihood_check',vals)
DIR2=np.array([1.,-1.])
if __name__=='__main__':check()
