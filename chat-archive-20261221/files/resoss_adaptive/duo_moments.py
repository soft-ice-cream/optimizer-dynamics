"""Two-dimensional Stein projection with Legendre polynomial vector fields."""
from common import *
from duo_obs import natural,constant
from posterior_gate import AMP
from scipy.special import softmax
from functools import lru_cache
@lru_cache(None)
def powers(degree):
    assert degree>=2
    return np.array([(k-l,l) for k in range(1,degree+1)for l in range(k+1)],dtype=int)
def fields(t,degree=3):
    a=powers(degree)
    x=np.asarray(t)
    z=np.polynomial.legendre.legvander(x,degree)
    h=x[...,None]
    ids=np.arange(degree+1)
    d=(np.roll(z,1,axis=-1)-h*z)*ids
    i,j=a.T
    y=z[...,0,i]*z[...,1,j]
    w=(d[...,0,i]*z[...,1,j])/(i*(i+1.)+j*(j+1.))
    v=(d[...,1,j]*z[...,0,i])/(i*(i+1.)+j*(j+1.))
    return y,w,v
def poly(x):
    a,b=x[...,0],x[...,1]
    return np.stack([a,b,.5*(3*a*a-1.),a*b,.5*(3*b*b-1.)],axis=-1)
@lru_cache(None)
def grid(n,triangles=False):
    x,w=np.polynomial.legendre.leggauss(n)
    a,b=np.meshgrid(x,x,indexing='ij')
    y=np.column_stack([a.ravel(),b.ravel()])
    wt=.25*np.outer(w,w).ravel()
    if triangles:
        y[:,1]=y[:,0]+.5*(1.-y[:,0])*(1.+y[:,1])
        wt*=.5*(1.-y[:,0])
        y=np.concatenate([y,y[:,::-1]])
        wt=np.tile(wt,2)
    assert max(abs(wt.sum()-1.),abs(wt@poly(y)).max())<1.e-11
    return y,wt
@lru_cache(None)
def tables(n,degree):
    t,w=grid(n)
    P,U,V=fields(t,degree)
    return t,w,P,U,V
def truncate(C):
    a,u=np.linalg.eigh(.5*(C+C.swapaxes(1,2)))
    return (u*np.maximum(0.,a)[:,None,:])@u.swapaxes(1,2)
def control(law,M=None,degree=3,nodes=14,jitter=1.e-6):
    s,H=law['s'],law['H']
    t,w,P,U,V=tables(nodes,degree)
    co=natural(s,H)
    weights=softmax(co@P[:,:5].T+np.log(w),axis=1)
    # T of the quadratic working law and residual conditional score noise.
    score=AMP*s[:,None,:]-AMP**2*(t@H)
    X=P[None,:,:]-score[:,:,0,None]*U-score[:,:,1,None]*V
    avg=weights@P[:,:5]
    Y=X.swapaxes(1,2)*weights[:,None,:]
    D=Y@P[:,:5]-Y.sum(-1,keepdims=True)*avg[:,None,:]
    G=Y@X
    if M is not None:
        C=(M-H)*AMP**2
        C=truncate(C)
        vu=U.T@(weights[:,:,None]*U)
        vv=V.T@(weights[:,:,None]*V)
        uv=U.T@(weights[:,:,None]*V)
        G+=C[:,0,0,None,None]*vu+C[:,1,1,None,None]*vv+C[:,0,1,None,None]*(uv+uv.swapaxes(1,2))
    diag=1./np.prod(2*powers(degree)+1.,axis=1)
    G+=jitter*np.diag(diag)
    B=np.linalg.solve(G,D).swapaxes(1,2)
    return B,avg
def correct(t,score,B,degree=3):
    P,U,V=fields(t/AMP,degree)
    X=P-AMP*(score[:,0,None]*U+score[:,1,None]*V)
    return P[:,:5]-np.einsum('nij,nj->ni',B,X)
def raw_integral(t,value,energy,nodes=40):
    from rbtheta import posterior
    H=value+t*energy
    a=np.column_stack([H.ravel(),-energy.ravel()])
    x,w=posterior(a,AMP,nodes)
    mu=(x*w).sum(1).reshape(-1,2)
    second=((1.5*x*x-.5)*w).sum(1).reshape(-1,2)
    return np.column_stack([mu,second[:,0],mu[:,0]*mu[:,1],second[:,1]])
def check():
    rows=[]
    for degree in (2,3,4):
        p,w=grid(32)
        t=AMP*p
        P,U,V=fields(p,degree)
        assert abs(P[:,:5]-poly(p)).max()<1.e-12
        assert np.max(abs(U[abs(p[:,0])>1.,:]),initial=0.)<1.e-10
        rr=np.random.default_rng(1980008000+degree)
        for j in range(6):
            A=rr.standard_normal((2,2))
            H=np.eye(2)*.1+3.*(A@A.T)
            s=rr.standard_normal(2)*2.
            if j==0:s*=0.;H*=0.
            score=s-t@H
            rho=softmax(np.log(w)+t@s-.5*(t*(t@H)).sum(1))
            C=np.array([[.35,-.23],[-.23,.18]])
            B,T=control(dict(s=s[None],H=H[None]),(H+C)[None],degree,32,0.)
            Vals=correct(t,score,np.broadcast_to(B,(len(t),*B.shape[1:])),degree)
            err=abs(rho@Vals-T[0]).max()
            M=P-AMP*(score[:,0,None]*U+score[:,1,None]*V)
            R=(Vals-T[0]).T@(rho[:,None]*M)
            G=np.stack([U,V],-1)
            aux=AMP**2*np.einsum('g,gni,ij,gmj->nm',rho,G,C,G,optimize=True)
            normal=abs(R-B[0]@aux).max()
            h=1.e-6
            u0=np.array([h,0.]);v0=u0[::-1]
            f=lambda z:fields(z,degree)
            diff=(f(p+u0)[1]-f(p-u0)[1]+f(p+v0)[2]-f(p-v0)[2])/(2.*h)
            div=abs(diff+P).max()
            a=np.column_stack([np.ones(len(p)),p[:,1]])
            boundary=max(abs(f(a)[1]).max(),abs(f(-a)[1]).max(),abs(f(a[:,::-1])[2]).max(),abs(f(-a[:,::-1])[2]).max())
            assert max(err,normal,boundary)<1.e-9 and div<1.e-8,(degree,j,err,normal,boundary,div)
            rows.append(dict(degree=degree,j=j,mean=err,normal=normal,div=div,boundary=boundary))
    save('duo_moments_check',rows)
    print({k:max(x[k]for x in rows)for k in list(rows[0])[2:]})
if __name__=='__main__':check()
