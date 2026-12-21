"""A non-neural baseline. Approximate the measured radius by a real Gaussian process.
Integrate the initial radius analytically and the nuisance parameters by Gauss-Legendre."""
from action_score import *
from scipy.special import ndtr
def grid(a,b,n):
    t,w=np.polynomial.legendre.leggauss(n)
    return zip(.5*(a+b)+.5*(b-a)*t,w/2)
def rules(eps,degrees=(2,2,4)):
    vals=[]
    for g,wg in grid(.055,.22,degrees[0]):
        for temp,wt in grid(.18,.75,degrees[1]):
            for sig,ws in grid(.018,.16,degrees[2]):
                a=np.exp(-g*eps*T)
                C=temp/2*(np.exp(-eps*g*abs(T[:,None]-T))-np.outer(a,a))+np.eye(len(T))*sig**2
                inv=np.linalg.inv(C);t=a*T;u=t*T
                sd=(a@inv@a)**-.5
                direct=np.column_stack([inv@a,inv@t,inv@u])
                log=np.log(ws*wg*wt*sd)-.5*np.linalg.slogdet(C)[1]
                vals.append([direct,sd,log,inv,a,t@inv@a,u@inv@a,t@inv@t,np.diag(C)])
    return [np.array(u) for u in zip(*vals)]
def moments(mu,sd,lo=np.sqrt(.45),hi=np.sqrt(1.85)):
    a=(lo-mu)/sd;b=(hi-mu)/sd
    v0=np.where(a>0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))
    c=sd*np.exp(-.5*a*a)/np.sqrt(2*np.pi)
    d=sd*np.exp(-.5*b*b)/np.sqrt(2*np.pi)
    out=[v0,mu*v0+c-d]
    for k in range(2,8):
        out.append(mu*out[-1]+(k-1)*sd*sd*out[-2]+lo**(k-1)*c-hi**(k-1)*d)
    return out
def posterior(x,rule,correct=False):
    r=np.sqrt(x)
    direct,sd,log,inv,a,h,k,j,C=rule
    if correct:
        # Taylor correction to the conditional radius mean, clipped only for the denominator.
        r=r[:,None,:]-C[None,:,:]/(2*np.maximum(.5,r.mean(1)[:,None,None]*a))
        l=np.einsum('nkt,ktp->pnk',r,direct)
    else:l=np.einsum('nt,ktp->pnk',r,direct)
    mu=l[0]*sd**2
    y=(r if correct else r[:,None,:])-mu[:,:,None]*a
    q=log[None]-np.einsum('nki,kij,nkj->nk',y,inv,y)*.5
    m=moments(mu,sd)
    # Scale by the largest actual contribution, including mass in interval.
    z=q+np.log(np.maximum(m[0],1.e-280))
    b=np.exp(np.minimum(q-z.max(axis=1,keepdims=True),650.))
    normal=inner(b,m[1])
    assert (normal>0.).all() and np.isfinite(normal).all()
    b/=normal[:,None]
    u,v=l[1],l[2]
    out={}
    for p in (1,2,3):
        i=2*p
        M=inner(b,m[i+1])
        U=inner(b,(u*m[i]-h*m[i+1]))*.5
        L=inner(b,(v*m[i]-k*m[i+1]))*.5
        H=inner(b,((u*u-j)*m[i-1]-2*u*h*m[i]+h*h*m[i+1]
            +(2*p-1)*(v*m[i-2]-k*m[i-1])))*.25
        O=U-5.5*inner(b,(l[0]*m[i]-m[i+1]/sd**2))*.5
        out.update({f'M{p}':M,f'U{p}':U,f'L{p}':L,f'H{p}':H,f'O{p}':O})
    return out
def apply(X,eps,m=2,n=1,degrees=(2,2,4),correct=True):
    rule=rules(eps,degrees)
    v=[]
    for j in (0,1):
        pieces=[posterior(z,rule,correct) for z in np.array_split(X[:,:,j],max(1,len(X)//1024))]
        v.append({k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]})
    return pair(*v,m,n)
def check():
    x,_=samples(64,67200000,.06)
    m=posterior(x,rules(.06,(1,1,1)))
    # Verify the moment algebra by integrating the 1-dimensional likelihood on a dense grid.
    a=np.exp(-.1375*.06*T);t=.465
    C=t/2*(np.exp(-.06*.1375*abs(T[:,None]-T))-np.outer(a,a))+.089**2*np.eye(12)
    B=np.linalg.inv(C)
    r,w=np.polynomial.legendre.leggauss(100)
    r=(np.sqrt(1.85)+np.sqrt(.45))/2+r*(np.sqrt(1.85)-np.sqrt(.45))/2
    D=np.sqrt(x)[:,None,:]-r[None,:,None]*a
    log=-np.einsum('nki,ij,nkj->nk',D,B,D)*.5
    mass=w*r*np.exp(log-log.max(1,keepdims=True));mass/=mass.sum(1,keepdims=True)
    u=a*T/(2*r[:,None])
    U=np.einsum('nki,ij,kj->nk',D,B,u)
    L=np.einsum('nki,ij,kj->nk',D,B,u*T)
    O=np.einsum('nki,ij,kj->nk',D,B,a*CLOCK/(2*r[:,None]))
    H=U**2-np.einsum('ki,ij,kj->k',u,B,u)-L/(2*r*r)
    exact=responses(r*r,U,L,H,O)
    diffs={k:abs(inner(mass,np.broadcast_to(exact[k],mass.shape))-v).max()/(1+abs(v).max()) for k,v in m.items()}
    print(max(diffs.values()))
    assert max(diffs.values())<1.e-8
    record('gls_check',diffs)
if __name__=='__main__':check()
