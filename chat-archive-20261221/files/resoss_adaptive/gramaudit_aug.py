"""Finite-noise version of the even-pair Gram estimator.

Uses gram_sensor's full matched Gaussian slope. The scale correction is
constructed from raw sensor normals, so its expectation is exactly zero
without approximating the clipped sample-variance law. Auxiliary rank maps
condition on static quantities other than one sensor standard deviation.
"""
from common import np
from gram_sensor import D0, correction, law, temporal
from gramaudit_anti import Static, SIG_LO, SIG_HI, AMP, outer, clipped, mirrored, raw, full_moments
from gram_fit import fit_cv, solve as regularized


def pooled_scale(d):
    K=d[7].shape[1]
    C=(1.-1./K**2)/12.
    a=temporal(K)[0]
    y=d[9][...,0]+1j*d[9][...,1]
    f=np.einsum('nkl,k->nl',y,a)
    residual=np.diff(y,axis=1)-f[:,None,:]/(C*K**1.5)
    V=np.mean(abs(residual)**2,axis=1)*(.25/(1.-1./(2.*C*K**3)))
    return V


def rank(sig,v,q):
    # Boundary supports are disjoint for v>0 and q>=0.
    a=np.sqrt(np.maximum(0.,SIG_LO**2-q)/np.maximum(1.e-300,v))
    b=np.sqrt(np.maximum(0.,SIG_HI**2-q)/np.maximum(1.e-300,v))
    a=np.clip(a,SIG_LO,SIG_HI)
    b=np.clip(b,SIG_LO,SIG_HI)
    width=SIG_HI-SIG_LO
    p=(a-SIG_LO)/width+(SIG_HI-b)/width
    r=np.where(a>SIG_LO,SIG_LO+p*(sig-SIG_LO),SIG_HI-p*(SIG_HI-sig))
    return r,p,a,b


def derivative(model,s,a,l):
    F,I,V=model.law(s,a)
    dF=np.zeros_like(F)
    dF[:,3+l]=.8*(1.-F[:,3+l]**2)
    v=dF[:,:,None]*F[:,None,:]
    dG=v+v.swapaxes(1,2)
    A=dG*V.sum(1)[:,None,None]-2.*outer(F)*V[:,l,None,None]
    B=AMP/3.*(dF*I.sum(1)[:,None]-F*I[:,l,None])
    return A/a[:,l,None,None],B/a[:,l,None]


def correction_rank(model,sig,q,V):
    # Linear interior plus transported boundary.
    s=sig*sig
    A=np.zeros((len(s),5,5))
    B=np.zeros((len(s),5))
    for l in (0,1):
        a=s+q
        now=s[:,l]*V[:,l]+q[:,l]
        z=clipped(now)-a[:,l]
        da,db=derivative(model,s,a,l)
        alt,p,_,_=rank(sig[:,l],V[:,l],q[:,l])
        new=s.copy()
        new[:,l]=alt*alt
        now=new[:,l]*V[:,l]+q[:,l]
        rem=p*(clipped(now)-now)
        ea,eb=derivative(model,new,new+q,l)
        A+=da*z[:,None,None]-ea*rem[:,None,None]
        B+=db*z[:,None]-eb*rem[:,None]
    return A,B


def nonlinear_rank(model,sig,q,V,strata=2):
    """Unbiased rank average for the full nonlinear denominator difference.

    Change one denominator at a time. Conditional on V and all coordinates
    except sigma_l, the clipped and interior intervals partition its support.
    Weighted copies of the original uniform rank integrate each interval
    without introducing an extra random draw. The first-order term must be
    centered using V_l, which is independent of all the quantities in it.
    """
    s=sig*sig
    adjusted=clipped(s*V+q)
    offset=s+q
    A0,B0=model.H0(s,offset)
    A,B=model.H0(s,adjusted)
    A=A-A0
    B=B-B0
    width=SIG_HI-SIG_LO
    for l in (0,1):
        v=V[:,l]
        scale=sig[:,l]
        z=(scale-SIG_LO)/width
        alt,pr,left,right=rank(scale,v,q[:,l])
        for i in range(strata+1):
            if i==0:
                w=pr
                x=alt
            else:
                w=(right-left)/(width*strata)
                x=left+(right-left)*(i-1+z)/strata
            t=s.copy()
            t[:,l]=x*x
            a=t+q
            if l==1:
                a[:,0]=adjusted[:,0]
            b=a.copy()
            b[:,l]=clipped(t[:,l]*v+q[:,l])
            A1,B1=model.H0(t,a)
            A2,B2=model.H0(t,b)
            da,db=derivative(model,t,a,l)
            linear=t[:,l]*(v-1.)
            A-=(A2-A1-da*linear[:,None,None])*w[:,None,None]
            B-=(B2-B1-db*linear[:,None])*w[:,None]
    return A,B


def process(d,m,la,t,extra=False):
    K=d[7].shape[1]
    minus=mirrored(d)
    p=raw(d,m,la,t)
    n=raw(minus,m,la,t)
    S,T=full_moments(*p,K,la,t)
    Q,U=full_moments(*n,K,la,t)
    A,X,W,R=correction(d,m,la,t)
    _,Y,_,V=correction(minus,m,la,t)
    model=Static(d,m,la)
    scale=pooled_scale(d)
    q=la*(2.*D0+(d[5]*abs(model.x))**2)/(6.*K**2)
    ca,cb=correction_rank(model,d[6],q,scale)
    out=dict(S=S,T=T,P=.5*(Q+S),H=.5*(T+U),A=A,X=X,W=W,R=R,
             truth=p[0]*(t*np.sqrt(K)/la)[:,None],
             X2=.5*(X+Y),R2=.5*(R+V),ca=ca,cb=cb)
    if extra:
        na,nb=nonlinear_rank(model,d[6],q,scale)
        out.update(na=na,nb=nb)
    return out


def get(d,method):
    paired=method.startswith('even')
    S,T,X,R=(d[k] for k in (('P','H','X2','R2') if paired else ('S','T','X','R')))
    A,W=d['A'],d['W']
    if 'rank' in method:
        A,W=A+d['ca'],W+d['cb']
    if 'nonlinear' in method:
        A,W=A+d['na'],W+d['nb']
    return S,T,A,X,W,R


def corrected(d,method):
    S,T,A,X,W,R=get(d,method)
    return S-A-X,T-W-R


def solve(d,method,ref,n):
    paired=method.startswith('even')
    count=n//2 if paired else n
    d={k:v[:count] for k,v in d.items()}
    if 'adaptive' in method:
        w,h,v,M,B,a=fit_cv(*get(d,method),ref,ridge=.002,prior=1.,cap=1.)
        return w,h,v
    S,T=corrected(d,method)
    return regularized(S.mean(0),T.mean(0),ref)


def panel(m,K,la,n,seed,extra=False,block=8192):
    out=[]
    size=min(128,max(1,block//K))
    from period_core import draws
    for j,i in enumerate(range(0,n,size)):
        key=seed+3*j
        d=draws(min(size,n-i),K,m,key)
        t=np.random.default_rng(key+1).uniform(-1.,1.,len(d[0]))
        out.append(process(d,m,la,t,extra=extra))
    return {k:np.concatenate([z[k]for z in out])for k in out[0]}
