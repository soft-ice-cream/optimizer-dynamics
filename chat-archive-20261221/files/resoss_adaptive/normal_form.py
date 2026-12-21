"""Independent real-coordinate kick jets, phase averages, and a direct likelihood derivative."""
from common import *
from scipy.special import i0e,i1e

def torus(M=19,r=(1.12,.93)):
    a,b=np.meshgrid(np.arange(M),np.arange(M),indexing='ij')
    return np.column_stack([r[0]*np.exp(2j*np.pi*a.ravel()/M),r[1]*np.exp(2j*np.pi*b.ravel()/M)])
def jets(z,m=2,n=1,frames=12,steps=32):
    # Real-coordinate half kicks. Coefficient k means [tau^k] for coupling strength tau.
    q=np.zeros(z.shape+(3,));p=np.zeros_like(q)
    q[...,0]=np.sqrt(2)*z.real
    p[...,0]=-np.sqrt(2)*z.imag
    phi=2*np.pi/steps*np.array([[n],[m]])
    co=np.cos(phi);si=np.sin(phi)
    def actions():
        return np.stack([.5*(q[...,0]**2+p[...,0]**2),
            q[...,0]*q[...,1]+p[...,0]*p[...,1],
            .5*(q[...,1]**2+p[...,1]**2)+q[...,0]*q[...,2]+p[...,0]*p[...,2]],axis=-1)
    def kick():
        x=q[:,0,0];y=q[:,1,0];u=q[:,0,1];v=q[:,1,1]
        xx=x**(m-1);yy=y**(n-1);xy=xx*yy
        h12=m*n*xy
        h11=m*(m-1)*x**(m-2)*yy*y if m>=2 else 0.
        h22=n*(n-1)*y**(n-2)*xx*x if n>=2 else 0.
        h=.5/steps
        p[:,0,1]-=h*m*xy*y
        p[:,1,1]-=h*n*xy*x
        p[:,0,2]-=h*(h11*u+h12*v)
        p[:,1,2]-=h*(h12*u+h22*v)
    out=[actions()]
    for j in range(frames-1):
        for i in range(steps):
            kick()
            q,p=q*co+p*si,p*co-q*si
            kick()
        out.append(actions())
    return np.stack(out,axis=1)
def summarize(z,m,n):
    I=abs(z[0])**2
    D=2.**(1-m-n)*I[0]**m*I[1]**n
    v=np.array([-m,n])
    grad=np.array([m/I[0],n/I[1]])*D
    J=2.**(1-.5*(m+n))*(z[:,0].conj()**m*z[:,1]**n).imag
    return I,v,D,v@grad,J
def den(x,I,s):
    # stable log pdf of |sqrt(I)+e|^2, each real component of e has std s
    t=np.sqrt(x*I)/s**2
    return -np.log(2*s**2)-.5*(np.sqrt(x)-np.sqrt(I))**2/s**2+np.log(i0e(t))
def derivatives(x,I,s):
    t=np.sqrt(x*I)/s**2
    b=i1e(t)/i0e(t)
    d=(np.sqrt(x/I)*b-1)/(2*s**2)
    dd=t**2*(1-b**2-2*b/t)/(4*I**2)
    return d,dd
def test(m,n,r):
    z=torus(19,r)
    I,v,D,g,j=summarize(z,m,n)
    A=jets(z,m,n)
    t=np.arange(A.shape[1])[:,None]
    e1=abs(A[...,1]-j[:,None,None]*t*v).max()
    e2=abs(A[...,2].mean(0)-.5*t*t*g*v).max()
    k=A[...,1].reshape(len(z),-1)
    cov=abs(k.T@k/len(z)-D*np.outer(t*v,t*v)).max()
    # Conditional on a fixed pair of initial actions. Average phases AFTER evaluation.
    obs=I+np.random.default_rng(65231111).normal(size=(len(t),2))*.09
    sig=np.array([.09,.14])
    d,dd=derivatives(obs,I,sig)
    L=(d*t*t).sum(0)
    U=(d*t).sum(0)
    V=(dd*t*t).sum(0)+U**2
    value=.5*g*(v@L)+.5*D*((v**2)@V+2*v.prod()*U.prod())
    first=(A[...,1]*d).sum((1,2))
    empirical=((A[...,2]*d+.5*A[...,1]**2*dd).sum((1,2))+.5*first**2).mean()
    rel=abs(empirical-value)/(1+abs(value))
    # Independent log-density finite difference, including the full Hessian.
    def fn(a):
        x=I+a*A[...,1]+a*a*A[...,2]
        return np.expm1((den(obs,x,sig)-den(obs,I,sig)).sum((1,2))).mean()
    def estimate(h):return .5*(fn(h)+fn(-h))/h**2
    h=3.e-5
    rich=(4*estimate(h*.5)-estimate(h))/3
    diff=abs(rich-value)/(1+abs(value))
    assert max(e1,e2,cov)<2.e-8 and rel<1.e-10 and diff<1.e-5,(e1,e2,cov,value,empirical,rich)
    return dict(m=m,n=n,r1=r[0],r2=r[1],slope_err=e1,mean_second_err=e2,cross_err=cov,
        likelihood=value,jet=empirical,richardson=rich,rel_jet=rel,rel_fd=diff)
def run():
    rows=[test(m,n,r) for m,n in [(1,1),(2,1),(3,1),(3,2)] for r in [(.79,1.19),(1.12,.93),(1.22,1.16)]]
    save('normal_form',rows)
    print({k:max(x[k] for x in rows) for k in ('slope_err','mean_second_err','cross_err','rel_jet','rel_fd')})
if __name__=='__main__':run()
