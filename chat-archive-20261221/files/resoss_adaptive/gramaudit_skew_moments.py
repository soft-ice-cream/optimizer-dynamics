"""Four-dimensional projected thermal cumulants and positive densities.

For a fixed set of weak-clock design variables we compute the leading
third and fourth cumulants without any simulation. Each directional
coefficient costs linear time in the number of physical kicks.
"""
from common import np
from itertools import combinations_with_replacement,permutations
from functools import lru_cache
from gramaudit_phase_erm import setup
from gramaudit_phase_slow import plan
from gramaudit_phase_compact import compact
from coframe_system import stack,S,njit,derivatives
from math import cos,sin,pi,sqrt

@lru_cache(None)
def power_basis(degree):
    terms=np.array(list(combinations_with_replacement(range(4),degree)))
    ids=np.empty((4,)*degree,dtype=int)
    for j,k in enumerate(terms):
        for p in permutations(k):ids[p]=j
    counts=np.bincount(ids.ravel())
    return terms,ids,counts

def directions():
    terms,ids,count=power_basis(4)
    x=np.array([np.bincount(t,minlength=4)for t in terms],float)
    return x/np.linalg.norm(x,axis=1)[:,None]

def recover(r,val,degree):
    terms,ids,count=power_basis(degree)
    A=np.prod(r[:,terms],axis=-1)*count
    if len(r)==len(terms):coef=np.linalg.solve(A,val)
    else:coef=np.linalg.lstsq(A,val,rcond=None)[0]
    return coef[ids],np.linalg.cond(A),np.max(abs(A@coef-val))

@njit
def quadratic(z,t,g,m,h,det,N):
    x=z.copy()
    H=np.zeros((N,4,3))
    T=np.zeros(4)
    rot=np.empty(4)
    for l in range(2):
        ang=(1 if l==0 else m)*2.*pi/S+(h*det if l else 0.)
        p=2*l
        rot[p]=-sin(ang)
        rot[p+1]=cos(ang)
        if m==3:
            v=(6. if l==0 else 2.)*t[l]*g[l]*h
            T[p]=v*rot[p]
            T[p+1]=v*rot[p+1]
    for j in range(N):
        if sqrt(2.)*max(abs(x[0]),abs(x[2]))>=4.:
            raise ArithmeticError('Fourth derivatives require a nonsaturated reference')
        f=derivatives(sqrt(2.)*x[0],sqrt(2.)*x[2],m)
        for l in range(2):
            p=2*l
            a=t[l]*g[l]*h/sqrt(2.)
            v=g[l]*x[p+1]+a*f[l]
            x0=x[p]
            x[p]=rot[p+1]*x0+rot[p]*v
            x[p+1]=-rot[p]*x0+rot[p+1]*v
            for y in range(p,p+2):
                H[j,y,0]=rot[y]*a*f[5+l]
                H[j,y,1]=rot[y]*a*f[6+l]
                H[j,y,2]=rot[y]*a*f[7+l]
    return x,H,T

@njit
def directional(steps,H,T,E,W,axes):
    N=len(steps)
    C=np.empty((N,4,4))
    source=np.empty((N,4,2))
    Y=W.copy()
    for j in range(N-1,-1,-1):
        C[j]=Y
        source[j]=Y@E
        Y=Y@steps[j]
    b=np.zeros(4)
    p=np.zeros(4)
    v=np.zeros(4)
    f=np.zeros(4)
    a=np.zeros(4)
    x=np.zeros(4)
    y=np.zeros(4)
    z=np.zeros(4)
    t=np.zeros(4)
    incoming=np.empty((N,2))
    values=np.empty((len(axes),4))
    for row in range(len(axes)):
        axis=axes[row]
        x.fill(0.)
        y.fill(0.)
        z.fill(0.)
        for j in range(N):
            u=x[0]
            w=x[2]
            d=y[0]
            l=y[2]
            incoming[j,0]=u
            incoming[j,1]=w
            c0=0.
            c1=0.
            for i in range(4):
                c0+=source[j,i,0]*axis[i]
                c1+=source[j,i,1]*axis[i]
            for i in range(4):
                b[i]=E[i,0]*c0+E[i,1]*c1
                v[i]=H[j,i,0]*u*u+2.*H[j,i,1]*u*w+H[j,i,2]*w*w
                f[i]=2.*(H[j,i,0]*u*d+H[j,i,1]*(u*l+w*d)+H[j,i,2]*w*l)
                f[i]+=T[i]*(u*u*w if i<2 else u*u*u)
                for k in range(4):
                    b[i]+=steps[j,i,k]*x[k]
                    v[i]+=steps[j,i,k]*y[k]
                    f[i]+=steps[j,i,k]*z[k]
            x[:]=b
            y[:]=v
            z[:]=f
        obs=axis@W
        values[row,0]=obs@x
        values[row,1]=obs@y
        values[row,2]=obs@z
        s=0.
        p.fill(0.)
        for j in range(N-1,-1,-1):
            u,w=incoming[j,0],incoming[j,1]
            p0=0.
            p1=0.
            for i in range(4):
                p0+=E[i,0]*p[i]
                p1+=E[i,1]*p[i]
                t[i]=0.
                a[i]=0.
                for k in range(4):
                    t[i]+=C[j,k,i]*axis[k]
                    a[i]+=steps[j,k,i]*p[k]
            s+=p0*p0+p1*p1
            for i in range(4):
                a[0]+=t[i]*(H[j,i,0]*u+H[j,i,1]*w)
                a[2]+=t[i]*(H[j,i,1]*u+H[j,i,2]*w)
            p[:]=a
        values[row,3]=s
    return values

def make_tensors(meta,q,standard):
    d=meta['d']
    x=stack(meta['a']['z'])[0]
    t=meta['a']['t'][0]
    v,H,T=quadratic(x,t,d.factors[0],d.m,d.h,d.detune,d.K*S)
    assert np.max(abs(v-q['end']))<1.e-10
    axes=directions()
    E=np.ascontiguousarray(q['initial'][:,:2])
    W=standard@meta['W']
    tau=directional(q['steps'],H,T,E,W,axes)
    c3,k3,e3=recover(axes,6.*tau[:,1],3)
    c4,k4,e4=recover(axes,24.*tau[:,2]+48.*tau[:,3],4)
    third=q['mixed']
    third=third+third.swapaxes(0,1)+third.transpose(1,2,0)
    ref=np.einsum('ia,abc->ibc',standard,standard@third@standard.T)
    var=standard@q['cov2']@standard.T
    check=np.einsum('ni,ij,nj->n',axes,var,axes)
    err=max(e3,e4,np.max(abs(c3-ref)),np.max(abs(tau[:,0]-check)))
    if err>1.e-9:raise ArithmeticError(('Disagreement in cumulant tensor',err))
    return c3,c4,err,max(k3,k4)

def sym4(x):
    return (x+x.transpose(0,2,1,3)+x.transpose(0,2,3,1))/3.

def weights(c3,c4):
    A=c3/6.
    R2=-.25*np.einsum('iab,jab->ij',c3,c3)
    pair=np.einsum('ija,kla->ijkl',c3,c3)
    R4=c4/24.-sym4(pair)/8.
    s=6.*np.square(A).sum()
    p=2.*np.square(R2).sum()
    q=24.*np.square(R4).sum()
    return dict(A=A,R2=R2,R4=R4,vs=s,v2=p,v4=q)

def make(meta):
    q=compact(meta,False)
    C=q['cov2']+q['cov4']
    W=np.linalg.inv(np.linalg.cholesky(C))
    c3,c4,err,cond=make_tensors(meta,q,W)
    coeff=weights(c3,c4)
    return dict(q=q,C=C,W=W,mu=q['two']+q['four'],delta=q['delta'],c3=c3,c4=c4,
                check=err,condition=cond,**coeff)

def source(K,scenario):
    meta=setup(K,scenario)
    d=make(meta)
    p=plan(meta)
    return meta,d,p
