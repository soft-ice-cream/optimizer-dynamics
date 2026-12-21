"""Vector-gain posterior controls in the coupled Gaussian proxy.

All inputs to a label are generated in training. Entries of the evidence
table are log prior-density + log p(z), two scores H, and I11, I12, I22
for the unshifted, centered slow experiment.  Conditional charts include
the anchor and are centered for both signs.  Outputs are divided by b.
"""
from common import np
from math import log,exp,expm1
from period_core import njit
from slowpair import mix,slopes,AMP
from gramaudit_orbit import three,four
from functools import lru_cache


@njit
def _dual(z,w,d,R,r,s2,nodes):
    n,M=z.shape[0],nodes.shape[1]
    out=np.empty((n,M,6))
    for i in range(n):
        ii=0 if nodes.shape[0]==1 else i
        s=s2[i,0]
        t=s2[i,1]
        p=r[i,0]
        q=r[i,1]
        X,Y,U,V=R[i,0],R[i,1],R[i,2],R[i,3]
        for k in range(M):
            A=nodes[ii,k,0]
            B=nodes[ii,k,1]
            C=nodes[ii,k,2]
            flag=nodes[ii,k,3]
            ll=h0=h1=i00=i01=i11=0.
            for j in range(len(w)):
                a=s+w[j]*A
                b=t+w[j]*B
                c=w[j]*C
                g=a+c*p*p
                e=b+c*q*q
                u=c*flag*p*q
                det=a*b+c*(a*q*q+b*p*p)+c*c*p*p*q*q*(1.-flag*flag)
                x=z[i,j,0]
                y=z[i,j,1]
                v=z[i,j,2]
                w0=z[i,j,3]
                ti=(e*v-u*w0)/det
                tj=(g*w0-u*v)/det
                rx=x/a
                ry=y/b
                ll+=log(a*b*det)+x*rx+y*ry+v*ti+w0*tj
                h0+=d[j]*(X*rx+U*ti)
                h1+=d[j]*(Y*ry+V*tj)
                i00+=d[j]*d[j]*(X*X/a+U*U*e/det)
                i01-=d[j]*d[j]*U*V*u/det
                i11+=d[j]*d[j]*(Y*Y/b+V*V*g/det)
            out[i,k,0]=-.5*ll
            out[i,k,1]=h0
            out[i,k,2]=h1
            out[i,k,3]=i00
            out[i,k,4]=i01
            out[i,k,5]=i11
    return out


def evidence(y,m,la,x,s2,grid,logweight=None):
    obs,w,d,b,r,R=mix.frame(y,m,la/y.shape[1],x=x)
    if grid.ndim==2:grid=grid[None]
    if grid.ndim!=3 or grid.shape[2]!=4 or len(grid) not in (1,len(y)):
        raise ValueError('Incorrect grid shape')
    if s2.shape!=(len(y),2) or not np.all(s2>0.):raise ValueError('Invalid sensor covariance')
    e=_dual(*[np.ascontiguousarray(v,float)for v in (obs,w,d,R,r,s2,grid)])
    if logweight is not None:e[:,:,0]+=logweight
    if not np.isfinite(e).all():raise ArithmeticError('Invalid slow experiment')
    return e


def proxy(x,z,t,m,la):
    y=z-z.mean(1,keepdims=True)+x[:,None,:]
    shift=slopes(z.shape[1],m,la,x)*t[:,None,:]
    return np.stack([y+shift,y-shift],axis=1)


def angles(d):
    """The last two thermal kicks follow the last displacement measurement."""
    return np.arctan2(d[7][:,-1,:,30],d[7][:,-1,:,31])


def six_frame(x):
    """Six directions in R^3, conditional on a scalar three-point chart."""
    nodes,p=three(x)
    a=np.sqrt(p)
    u=np.cross(a,np.sqrt(3.)*a*nodes)
    beta=np.sqrt(2.-p*(4.+3.*nodes**2))
    v=np.cross(beta,np.array([1.,0.,0.]))
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    w=np.cross(beta,v)
    frame=np.stack([u,v,w],axis=2)/np.sqrt(3.*p[:,:,None])
    index=np.argmin(abs(nodes-x[:,None]),axis=1)
    axis=frame[np.arange(len(x)),index]
    r=np.cross(axis,np.array([1.,0.,0.]))
    r/=np.linalg.norm(r,axis=1,keepdims=True)
    s=np.cross(axis,r)
    return nodes,p,frame,axis,r,s


def six(t,phi,details=False):
    x,y=t.T
    nodes,p,frame,axis,r,s=six_frame(x)
    z=y[:,None]*axis+np.sqrt(np.maximum(0.,1.-y*y))[:,None]*(
                                      np.cos(phi)[:,None]*r+np.sin(phi)[:,None]*s)
    y0=frame[:,:,0]*z[:,0,None]
    y1=np.einsum('nki,ni->nk',frame[:,:,1:],z[:,1:])
    q=np.stack([np.tile(nodes,(1,2)),np.column_stack([y0+y1,y0-y1])],axis=2)
    prob=.5*np.tile(p,(1,2))
    if details:
        v=np.concatenate([frame,frame*np.array([1.,-1.,-1.])],axis=1)
        return q,prob,v,z
    return q,prob


def chart(t,name,rng=None,phase=None):
    """For the reflected branch reflect every point, using the same weights."""
    n=len(t)
    if name=='triangle':
        phi=rng.uniform(0.,2.*np.pi,t.shape) if phase is None else phase
        y=np.sqrt(.75*np.maximum(0.,1.-t*t))*np.cos(phi)
        return np.stack([t,-.5*t+y,-.5*t-y],axis=1),np.full((n,3),1./3.)
    if name=='frame6':
        return six(t,rng.uniform(0.,2.*np.pi,n) if phase is None else phase[:,0])
    if name=='rotate':
        w=t[:,::-1]*np.array([-1.,1.])
        return np.stack([t,w,-t,-w],axis=1),np.full((n,4),.25)
    if name=='binary':
        return np.stack([t,-t],axis=1),np.full((n,2),.5)
    if name in ('tensor9','tensor16'):
        orb=three if name=='tensor9'else four
        a,p=orb(t[:,0])
        b,q=orb(t[:,1])
        x=np.stack([np.repeat(a,b.shape[1],1),np.tile(b,(1,a.shape[1]))],axis=2)
        return x,(p[:,:,None]*q[:,None,:]).reshape(n,-1)
    raise KeyError(name)


@njit
def centered(e,t,x,w,b,A=AMP):
    """Use a centered positive chart containing the exact anchor t."""
    n,h=e.shape[:2]
    out=np.empty((n,2,2))
    W=A*b
    for a in range(n):
        for j in range(2):
            s=1.-2.*j
            peak=-1.e300
            for k in range(h):
                ll,u,v,g,c,d=e[a,k]
                peak=max(peak,ll)
                for r in range(x.shape[1]):
                    p=s*W*(x[a,r,0]-t[a,0])
                    q=s*W*(x[a,r,1]-t[a,1])
                    peak=max(peak,ll+p*(u-.5*g*p)+q*(v-.5*d*q-p*c))
            den=nx=ny=0.
            for k in range(h):
                ll,u,v,g,c,d=e[a,k]
                initial=exp(ll-peak)
                for r in range(x.shape[1]):
                    p=s*W*(x[a,r,0]-t[a,0])
                    q=s*W*(x[a,r,1]-t[a,1])
                    change=p*(u-.5*g*p)+q*(v-.5*d*q-p*c)
                    m=exp(ll+change-peak)
                    den+=m*w[a,r]
                    z=(-m*expm1(-change) if change>=0. else initial*expm1(change))*w[a,r]
                    nx+=x[a,r,0]*z
                    ny+=x[a,r,1]*z
            out[a,j,0]=s*nx/(b*den)
            out[a,j,1]=s*ny/(b*den)
    return out


@njit
def hermite(e,t,b,A=AMP):
    """Return ordinary sign-pair posterior, H1 and H3 from the same evidence."""
    n,h=e.shape[:2]
    out=np.empty((3,n,2,2))
    W=A*b
    Q=.5*W*W
    v=1./3.
    m4=.2
    for a in range(n):
        x,y=t[a,0],t[a,1]
        for j in range(2):
            s=1.-2.*j
            top=peak=-1.e300
            for k in range(h):
                ll,u,w,g,c,d=e[a,k]
                q=s*W*(x*u+y*w)
                r=Q*(g*x*x+2.*x*y*c+d*y*y)
                peak=max(peak,ll,ll-2.*q-4.*r)
                top=max(top,ll-q-r-Q*(g+d+2.*abs(c)))
            den=num=du=dd=x1=y1=x3=y3=nx=ny=0.
            for k in range(h):
                ll,u,w,g,c,d=e[a,k]
                q=s*W*(x*u+y*w)
                I=g*x*x+2.*x*y*c+d*y*y
                r=Q*I
                change=-2.*q-4.*r
                initial=exp(ll-peak)
                other=exp(ll+change-peak)
                den+=.5*(initial+other)
                num+=.5*(other*expm1(-change) if change>=0. else -initial*expm1(change))
                damp=Q*(g+d+2.*abs(c))
                m=exp(ll-q-r-damp-top)
                X=u+s*W*(g*x+c*y)
                Y=w+s*W*(c*x+d*y)
                z=x*X+y*Y
                H=z*z-I
                V=v*(X*X+Y*Y-g-d)
                du+=m*(1.+damp+Q*V)
                dd+=m*Q*(H-V)
                x1+=m*(v*X-x*z)
                y1+=m*(v*Y-y*z)
                zx=m4*X*(X*X-3.*g)+3.*v*v*(X*(Y*Y-d)-2.*Y*c)
                zy=m4*Y*(Y*Y-3.*d)+3.*v*v*(Y*(X*X-g)-2.*X*c)
                bx=A*((1.+damp)*v*X+(Q/3.)*zx)
                by=A*((1.+damp)*v*Y+(Q/3.)*zy)
                nx+=m*bx
                ny+=m*by
                p=A*z*(1.+damp+(Q/3.)*(z*z-3.*I))
                x3+=m*(bx-p*x)
                y3+=m*(by-p*y)
            raw=s*num/(b*den)
            ratio=exp(top-peak)/den
            out[0,a,j,0]=x*raw
            out[0,a,j,1]=y*raw
            out[1,a,j,0]=x*raw+ratio*A*x1
            out[1,a,j,1]=y*raw+ratio*A*y1
            out[2,a,j,0]=x*raw+ratio*(x3+dd*(nx/du))
            out[2,a,j,1]=y*raw+ratio*(y3+dd*(ny/du))
    return out


def transformed(e,t,b,A=AMP):
    """Actual potentials at Y_+ and Y_-, with t measured on the unit square."""
    h=e[:,:,1:3]
    I=e[:,:,[3,4,4,5]].reshape(h.shape+(2,))
    move=t[:,None,None,:]*(A*b*np.array([1.,-1.])[None,:,None,None])
    k=np.einsum('nmij,nsj->nsmi',I,move[:,:,0,:])
    h0=h[:,None,:,:]+k
    ll=e[:,None,:,0]-np.sum(move*(h0-.5*k),axis=-1)
    return np.concatenate([ll[:,:,:,None],A*b*h0,np.broadcast_to((A*b)**2*e[:,None,:,3:],k.shape[:-1]+(3,))],axis=-1)


@lru_cache(None)
def rule(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return x,w*.5


@njit
def integrate(z,grid,w):
    """Direct tensor Gauss integration for two means on the physical square."""
    n,h=z.shape[:2]
    out=np.empty((n,2))
    for i in range(n):
        m=nx=ny=0.
        peak=-1.e300
        for j in range(h):
            l,u,v,g,c,d=z[i,j,:6]
            for a in range(len(grid)):
                x=grid[a]
                ll=l+x*(u-.5*x*g)
                t=v-c*x
                for k in range(len(grid)):
                    y=grid[k]
                    q=ll+y*(t-.5*y*d)
                    if q>peak:
                        r=exp(peak-q)
                        m*=r
                        nx*=r
                        ny*=r
                        peak=q
                    r=exp(q-peak)*w[a]*w[k]
                    m+=r
                    nx+=x*r
                    ny+=y*r
        out[i,0]=nx/m
        out[i,1]=ny/m
    return out


def continuous(e,t,b,n=12,A=AMP):
    z=transformed(e,t,b,A).reshape(-1,e.shape[1],6)
    return integrate(z,*rule(n)).reshape(-1,2,2)/b
