"""Gaussian filter bank derived from the resonant averaged diffusion. History only."""
from common import *
from features import unit
from functools import lru_cache
from itertools import product
GRID=levels.GRID
def drift(k=2):
    # Prior covariance of the two slow angular velocities with uniformly distributed initial phase.
    assert k==2
    a,b=.45,1.85
    E=(a+b)/2.
    M2=(a*a+a*b+b*b)/3.
    inv=np.log(b/a)/(b-a)
    kap=.5*(.28**2+.28*.96+.96**2)/3.
    U=np.array([[kap*E,kap*E/4.],[kap*E/4.,1.3**2/3.+kap*M2*inv/16.]])
    D=.1375*.465*inv
    return U,D
def gaussian_filter(Q,R,U,n=11):
    # All linear combinations in coordinates [2 theta1, theta2] relative to the last observation.
    T=2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1)
    C=np.kron(np.eye(n),Q)+np.kron(T,R)+np.kron(np.ones((n,n)),U)
    sign,logdet=np.linalg.slogdet(C)
    assert sign>0
    W=np.linalg.inv(C)
    proj=np.array([[1.,0.],[0.,1.],[-1.,1.]])
    F=[];M=[];V=[]
    for h in GRID:
        A=np.tile(h*U,(1,n))
        A[:,-2:]-=R
        K=A@W
        cov=h*Q+2*R+h*h*U-K@A.T
        assert np.linalg.eigvalsh(cov).min()>0.
        F.append(K)
        V.append(cov)
        M.append(np.exp(-.5*np.diag(proj@cov@proj.T)))
    return W,logdet,np.array(F),np.array(M),np.array(V)
def quad(a,b,n):
    x,w=np.polynomial.legendre.leggauss(n)
    return list(zip(.5*(a+b+(b-a)*x),w*.5))
def settings(mode,eps):
    U,D=drift()
    U=U*eps**2
    rates=quad(.5,1.75,4)
    senses=quad(.018,.16,3)
    rhos=[0.,1.]
    if mode=='nodev':U[:]=0.
    if mode=='linear':U=np.diag([0.,eps**2*1.3**2/3.])
    if mode=='indep':rhos=[0.]
    if mode=='shared':rhos=[1.]
    if mode=='continuous':rhos=[0.,.25,.5,.75,1.]
    if mode=='coarse':rates=quad(.5,1.75,3);senses=quad(.018,.16,2)
    if mode=='fixed':rates=[(1.125,1.)];senses=[(.1,1.)]
    if mode=='nosensor':senses=[(0.,1.)]
    if mode=='generic':
        U=np.eye(2)*eps**2*.5
        D=.065
        rhos=[0.,.95]
    for rho,(s,w),(x,v),(y,t) in product(rhos,rates,senses,senses):
        Q=4.*s*s*eps*np.array([[1.,rho],[rho,1.]])+eps*D*np.diag([4.,1.])
        R=np.diag([4*x*x,y*y])*np.log(1.85/.45)/(1.85-.45)
        yield rho,w*v*t/len(rhos),Q,R,U
@lru_cache(None)
def filters(mode='std',eps=.06):
    return [(rho,np.log(p),*gaussian_filter(Q,R,U)) for rho,p,Q,R,U in settings(mode,eps)]
def observe(past):
    x,y=unit(past).transpose(2,0,1)
    a=2*np.angle(x[:,1:]*x[:,:-1].conj())
    b=np.angle(y[:,1:]*y[:,:-1].conj())
    c=a+np.angle(np.exp(1j*(b-a)))
    return np.stack([a,b],-1).reshape(len(x),-1),np.stack([a,c],-1).reshape(len(x),-1)
def components(past,mode='std',eps=.06):
    independent,shared=observe(past)
    W=[];mu=[];att=[]
    f=filters(mode,eps)
    for rho,prior,prec,det,K,M,V in f:
        x=shared if rho>.5 and mode!='principal' else independent
        W.append(prior-.5*(np.einsum('ij,ij->i',x@prec,x)+det))
        mu.append((x@K.reshape(8,-1).T).reshape(len(x),4,2))
        att.append(M)
    w=np.stack(W,1)
    mu=np.stack(mu,1)
    att=np.stack(att,0)
    return w,mu,att
def mix(logits,mu,att,temp=1.):
    w=np.exp((logits-logits.max(1,keepdims=True))/temp)
    w/=w.sum(1,keepdims=True)
    a=np.exp(1j*mu[...,0]);b=np.exp(1j*mu[...,1])
    m=np.stack([(w[:,:,None]*(v*att[None,:,:,k])).sum(1) for k,v in enumerate([a,b,b*a.conj()])],-1)
    return m,w
def project(m,ridge=0.):
    A,B,C=m.transpose(2,0,1)
    den=1.-abs(A)**2+ridge
    assert den.min()>0.
    g=(C-B*A.conj())/den
    return np.stack([B-g*A,g],-1)
def predict_filter(past,mode='std',eps=.06,temp=1.):
    m,w=mix(*components(past,mode,eps),temp)
    return project(m),m,w@np.array([q[0] for q in filters(mode,eps)])
def loss(coef,label):
    d,g=coef.transpose(2,0,1)
    A,B,C=label.transpose(2,0,1)
    return 1.+abs(d)**2+abs(g)**2+2*(d.conj()*(g*A-B)-g.conj()*C).real
def residual(coef,label):
    d,g=coef.transpose(2,0,1)
    A,B,C=label.transpose(2,0,1)
    return np.stack([A,B-d-g*A,C-g-d*A.conj()],-1)
def check():
    rng=np.random.default_rng(30500000)
    err=0.;vmin=1.;iderr=0.
    for i in range(12):
        # Direct covariance via a separate design matrix from all raw latent increments and errors.
        r,p,Q,R,U=list(settings('std',.06))[i*5]
        n=11;t=n+8
        Z=np.zeros((2*(t+1),2*(2*t+2)))
        C=np.zeros((Z.shape[1],Z.shape[1]))
        for j in range(t+1):
            Z[2*j:2*j+2,:2*j]=np.tile(np.eye(2),(1,j))
            Z[2*j:2*j+2,2*t+2*j:2*t+2*j+2]=np.eye(2)
            Z[2*j:2*j+2,-2:]=j*np.eye(2)
        C[:2*t,:2*t]=np.kron(np.eye(t),Q)
        C[2*t:-2,2*t:-2]=np.kron(np.eye(t+1),R)
        C[-2:,-2:]=U
        design=np.diff(Z.reshape(t+1,2,-1),axis=0)[:n].reshape(2*n,-1)
        W,det,F,att,V=gaussian_filter(Q,R,U)
        err=max(err,abs(design@C@design.T-np.linalg.inv(W)).max())
        for h,j in enumerate(GRID):
            A=Z[2*(n+j):2*(n+j)+2]-Z[2*n:2*n+2]
            err=max(err,abs(A@C@design.T@W-F[h]).max(),abs((A-F[h]@design)@C@(A-F[h]@design).T-V[h]).max())
    x=rng.normal(size=(64,12,2))+1j*rng.normal(size=(64,12,2))
    for mode in ('std','indep','shared','linear','generic','nosensor','continuous','coarse'):
        u,m,p=predict_filter(x,mode)
        vmin=min(vmin,float(np.min(loss(u,m))))
        iderr=max(iderr,abs(residual(u,m)[...,1:]).max())
        assert p.min()>=-1e-12 and p.max()<1+1e-12
    assert err<5e-12 and vmin>0 and iderr<2e-12
    record('filter_check',dict(max_block_error=err,projection=iderr,min_risk=vmin))
    print(err,iderr,vmin)
if __name__=='__main__':check()
