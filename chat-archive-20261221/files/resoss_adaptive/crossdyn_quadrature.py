"""A non-learning likelihood mixture over thermal, damping, clock and sensor parameters.
The slow increment likelihood is a local approximation, even at fine quadrature.
"""
from crossdyn_spec import *
from crossdyn_analytic import gain_slope
from scipy.special import logsumexp,softmax
from itertools import product
from math import log
from numba import njit

def grid(orders=(2,2,3,3)):
    intervals=((.2,.70),(.06,.18),(.22,.85),(.015,.135))
    axes=[]
    for (a,b),order in zip(intervals,orders):
        q,w=np.polynomial.legendre.leggauss(order)
        axes.append([(a+(b-a)*(x+1.)/2.,np.log(p/2.)) for x,p in zip(q,w)])
    return np.array([[u[0] for u in v]+[sum(u[1] for u in v)] for v in product(*axes)])

@njit
def evaluate(rad,dr,da,A,J,params,a,b,eps,sd):
    n,k=rad.shape
    mat=np.empty((n,len(params),3))
    for i in range(n):
        for z in range(len(params)):
            F,gamma,nu,sig,lw=params[z]
            sig2=sig*sig;D=F*gamma
            sr=hr=st=ht=quad=det=xc=wc=cc=0.
            p0=p1=x0=x1=y0=y1=yc=0.
            jac0=jac1=0.
            for j in range(k):
                r=rad[i,j]
                # Two independent scalar innovations. Prior detuning is
                # analytically integrated via one rank-one update below.
                d0=eps*D*(2./3.)+2.*sig2
                d1=d0+eps*nu*nu*r*r*(2./3.)
                x=dr[i,j]+eps*(gamma*r-.5*D/r)
                t=da[i,j]*r
                w=eps*r*A[i,j]
                c=sd*eps*r
                y=h=w
                if j:
                    q0=eps*D/6.-sig2
                    q1=q0+eps*nu*nu*rad[i,j-1]*r/6.
                    v0=q0/p0;v1=q1/p1
                    d0-=q0*v0;d1-=q1*v1
                    x-=v0*x0;t-=v1*x1
                    y-=v0*y0;h-=v1*y1;c-=v1*yc
                p0=d0;p1=d1;x0=x;x1=t;y0=y;y1=h;yc=c
                sr+=x*y/d0;hr+=y*y/d0
                st+=t*h/d1;ht+=h*h/d1
                xc+=t*c/d1;wc+=h*c/d1;cc+=c*c/d1
                quad+=x*x/d0+t*t/d1
                det+=log(d0*d1)
                jac0+=.5*eps*(gamma+.5*D/(r*r))
                jac1+=.5*eps*J[i,j]
            den=1.+cc
            quad-=xc*xc/den;det+=log(den)
            st-=xc*wc/den;ht-=wc*wc/den
            mat[i,z,0]=lw-.5*(quad+det)+jac0
            mat[i,z,1]=a*st+b*(-sr+jac1)
            mat[i,z,2]=a*a*ht+b*b*hr
    return mat

def likelihood(y,law,params=None,tau=TAU,sd=SIGMA_DET):
    r=abs(y)
    mid=np.maximum(.15,.5*(r[:,1:]+r[:,:-1]))
    angle=np.angle(y[:,1:]*y[:,:-1].conj())
    A=gain(mid**2);J=gain_slope(mid)
    return evaluate(mid,np.diff(r,axis=1),angle,A,J,grid() if params is None else params,*LAW[law],tau/y.shape[1],sd)

def score(theta,co,order=40):
    n=len(theta)
    x,w=np.polynomial.legendre.leggauss(order)
    w=np.log(.5*w)
    a,b,h=co.transpose(2,0,1)
    def calc(t):
        t=t[:,None,:]
        L=a[:,:,None]+t*(b[:,:,None]-.5*t*h[:,:,None])
        return logsumexp(L,axis=1)
    shape=(n,order)
    full=calc(np.broadcast_to(x*AMP,shape))+w
    logZ=logsumexp(full,axis=1)
    at=calc(theta[:,None])[:,0]
    p=.5*(1.+theta/AMP)
    sub=calc(AMP*((x+1.)*p[:,None]-1.))+w
    out=np.stack([at-logZ,p*np.exp(logsumexp(sub,axis=1)-logZ),AMP*(softmax(full,axis=1)@x)],axis=1)
    if not np.isfinite(out).all():raise ArithmeticError('Invalid posterior')
    return out

def assess(y,theta,law,params=None,batch=256):
    out=[]
    for i in range(0,len(theta),batch):
        a=slice(i,i+batch)
        out.append(score(theta[a],likelihood(y[a],law,params)))
    return np.concatenate(out)

def verify():
    from crossdyn_plan import path,CACHE
    from crossdyn_analytic import working
    rows=[]
    for law in LAW:
        d=load(path(CACHE,law,0,True))['test']
        y=d['obs'][:256];theta=d['theta'][:256]
        params=grid()
        a=likelihood(y,law,params)
        n,k=y.shape
        eps=TAU/k
        r=abs(y);rm=np.maximum(.15,.5*(r[:,1:]+r[:,:-1]))
        dphi=np.angle(y[:,1:]*y[:,:-1].conj())
        step=eps*rm*gain(rm**2)
        eye=np.eye(k-1);near=np.eye(k-1,k=1)+np.eye(k-1,k=-1)
        W=2.*eye/3.+near/6.
        qa,qb=LAW[law]
        for j in (0,8,17,35):
            F,gam,nu,sig,lp=params[j]
            D=F*gam
            M=eps*D*W+sig**2*(2*eye-near)
            T=M+(eps*nu**2*W+SIGMA_DET**2*eps**2)*rm[:,None,:]*rm[:,:,None]
            jac0=.5*eps*np.sum(gam+.5*D/rm**2,1)
            jac1=.5*eps*gain_slope(rm).sum(1)
            for v in (0.,-.8,1.):
                da=np.diff(r,axis=1)+eps*(gam*rm-.5*D/rm)+qb*step*v
                dx=rm*dphi-qa*step*v
                obs=np.sum(da*np.linalg.solve(M,da.T).T+dx*np.linalg.solve(T,dx[...,None])[...,0],1)
                ref=lp-.5*(obs+np.linalg.slogdet(M)[1]+np.linalg.slogdet(T)[1])+jac0+qb*v*jac1
                err=abs(ref-a[:,j,0]-v*(a[:,j,1]-.5*v*a[:,j,2])).max()
                if err>1.e-8:raise ArithmeticError('Dense likelihood mismatch')
                rows.append(dict(law=law,node=j,theta=v,err=err))
        v=score(theta,a);u=score(theta,a,96)
        if np.max(abs(v-u))>1.e-8:raise ArithmeticError('Unit integral discrepancy')
        base=working(y,law)
        assert np.max(abs(base-d['features'][:len(y)]))<1.e-10
        print(law,'dense',max(x['err'] for x in rows),'order',np.max(abs(v-u)),flush=True)
    save('crossdyn_mixture_check',rows)
if __name__=='__main__':verify()
