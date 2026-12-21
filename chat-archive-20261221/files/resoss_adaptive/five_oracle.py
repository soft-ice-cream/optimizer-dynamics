"""Five-real-statistic limit oracle for node_physics, using independent node priors.

Public API
----------
stats(y, view='full') -> C.T @ Y, (Q @ A).T @ Y, ||Q @ Y||**2 (row batched).
factors(y, view='full') -> posterior m and r, each [B,2], coordinates (q0,p0).
from_stats(cy, ay, energy, view='full') -> same, using precomputed inputs.
with_energy(y, view='frame') -> retain projected directions and add raw energy.
linear_factors(y, rank=4) -> project onto a rank-r space containing C and A.

The returned node factors give the coefficient for beta=lambda*epsilon.
The proposed edge logit to first order is logit(p) + beta*(r_i@m_j+r_j@m_i).
No graph or parameter labels are required. All arithmetic is float64.
"""
import os
if __name__=="__main__":
    for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[_key]="1"
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre, roots_hermitenorm, i0e, i1e, ndtr

S=32
P=16
T=12
N=P*T
M=N//2
LO=.018
HI=.16
R_IN=np.sqrt(.9)
R_OUT=np.sqrt(3.7)
OMEGA=2*np.pi/S
_t=2*np.arange(N)
C=np.column_stack([np.cos(_t*OMEGA),np.sin(_t*OMEGA)])
A=-np.column_stack([_t*np.sin(_t*OMEGA),
                    np.sin(_t*OMEGA)/np.tan(OMEGA)-_t*np.cos(_t*OMEGA)])/(2*S)
_FRAME=np.kron(np.eye(T),C[:P]/np.sqrt(P/2))
_RANK={"full":N,"frame":2*T,"global":2}
_CA=C.T@A
_QA={"full":A,"frame":_FRAME@(_FRAME.T@A),"global":C@(_CA/M)}
for _v in (C,A,_FRAME,_CA,*_QA.values()):_v.flags.writeable=False


def _input(y):
    y=np.asarray(y)
    if np.iscomplexobj(y):raise ValueError("Expected a real scalar displacement record")
    if y.ndim==3 and y.shape[1:]==(T,P):y=y.reshape(len(y),N)
    if y.ndim!=2 or y.shape[1]!=N:raise ValueError("Expected y[B,12,16] or y[B,192]")
    y=np.asarray(y,dtype=float)
    if not np.isfinite(y).all():raise ValueError("Observations must be finite")
    return y


def stats(y,view="full"):
    """Return three statistics. Q projects to raw, per-period or whole-history carriers."""
    if view not in _RANK:raise ValueError("Choose full, frame or global")
    y=_input(y)
    cy=y@C
    if view=="global":
        return cy,cy@(_CA/M),np.einsum("bi,bi->b",cy,cy)/M
    z=y if view=="full" else y@_FRAME
    return cy,y@_QA[view],np.einsum("bi,bi->b",z,z)


@lru_cache(None)
def _legendre(n):
    u,w=roots_legendre(n)
    return .5*(u+1),.5*w


@lru_cache(None)
def _hermite(n):
    if n<2 or n%2:raise ValueError("Use a positive even Hermite order")
    u,w=roots_hermitenorm(n)
    return u[u>0]**2,2*w[u>0]/np.sqrt(2*np.pi)


def _sigma_rule(effective,rank,order):
    """Gauss-Legendre in log sigma on a data-adaptive interval, in normalized scale.

    effective = orthogonal residual energy + M * (distance to the annulus)**2.
    The remaining annular probability is exponentially rescaled in _annulus.
    """
    k=rank-3
    left=np.full_like(effective,np.log(LO))
    right=np.full_like(effective,np.log(HI))
    if k>0:
        mode=np.clip(.5*np.log(np.maximum(effective/(P*k),LO**2)),left,right)
    else:
        mode=right
    z=effective/(2*P)*np.exp(-2*mode)
    def delta(dx):
        return -k*dx-z*np.expm1(-2*dx)
    # Keep both tails down to at least exp(-52). Bisection uses the outside endpoint.
    def trim(edge):
        dx=edge-mode
        outside=delta(dx)<-52.
        if not outside.any():return dx
        a=np.where(outside,0.,1.)
        b=np.ones_like(a)
        for _ in range(22):
            mid=(a+b)*.5
            close=delta(dx*mid)>=-52.
            a=np.where(close,mid,a)
            b=np.where(close,b,mid)
        return b*dx
    lo,hi=trim(left),trim(right)
    z=z[:,None]
    u,w=_legendre(order)
    dx=lo[:,None]+(hi-lo)[:,None]*u
    weight=np.exp(delta(dx))*w
    invrho=np.exp(-2*(mode[:,None]+dx))/P
    return weight,invrho,(-k*mode-z[:,0]+np.log(hi-lo))


def _radial_scaled(r,v,order=36):
    """Rare out-of-support inputs. Radial Bessel quadrature after removing the tail exponent."""
    out=np.empty_like(r);der=np.empty_like(r)
    u,w=_legendre(order)
    for off in range(0,len(r),4096):
        ix=slice(off,off+4096)
        x=r[ix,None];s2=v[ix,None]
        lo=x<R_IN
        center=np.where(lo,R_IN,R_OUT)
        dist=np.abs(center-x)
        width=np.minimum(R_OUT-R_IN,110*s2/(np.sqrt(dist**2+110*s2)+dist))
        step=u*width
        rad=center+np.where(lo,step,-step)
        arg=rad*x/s2
        area=np.exp(-step*(dist+.5*step)/s2)*(rad/s2)*width*w
        p2=(area*i0e(arg)).sum(1)
        quotient=np.divide(i1e(arg),x,out=(rad/(2*s2)).copy(),where=x!=0.)
        p4=(area*rad*quotient).sum(1)
        out[ix]=p2;der[ix]=p2-p4
    return out,der


def _inside(r,v,method):
    """Annulus probability and df=2 minus df=4 mass, for inputs near the annulus."""
    s=np.sqrt(v)
    near_in=r<.5*(R_IN+R_OUT)
    if method=="ncx2":
        from scipy.stats import ncx2
        p2=np.empty_like(r);p4=np.empty_like(r)
        for mask,fn,a,b in ((near_in,ncx2.sf,R_IN,R_OUT),
                            (~near_in,ncx2.cdf,R_OUT,R_IN)):
            if mask.any():
                lam=r[mask]**2/v[mask]
                aa=a*a/v[mask];bb=b*b/v[mask]
                p2[mask]=fn(aa,2,lam)-fn(bb,2,lam)
                p4[mask]=fn(aa,4,lam)-fn(bb,4,lam)
        diff=p2-p4
    else:
        # Integrate the transverse Gaussian. Negative longitudinal half-axis is
        # below 1e-35 here (r >= R_IN-.12). Use the appropriate one-sided tail.
        z2,w=_hermite(20)
        p2=np.ones_like(r)
        active=(r-R_IN<9*s)|(R_OUT-r<9*s)
        if active.any():
            x=r[active,None]
            vv=v[active,None]
            ss=s[active,None]
            inner=np.sqrt(R_IN*R_IN-vv*z2)
            outer=np.sqrt(R_OUT*R_OUT-vv*z2)
            sign=np.where(near_in[active,None],1.,-1.)
            prob=sign*(ndtr(sign*(x-inner)/ss)-ndtr(sign*(x-outer)/ss))
            p2[active]=prob@w
        # The noncentral chi-square recurrence reduces the df difference to two
        # boundary densities. This avoids loss of precision away from the annulus edges.
        def flux(bound):
            return (bound/r)*np.exp(-.5*(bound-r)**2/v)*i1e(bound*r/v)
        diff=flux(R_OUT)-flux(R_IN)
    dist=np.maximum(np.maximum(R_IN-r,r-R_OUT),0.)
    scale=np.exp(.5*dist**2/v)
    return p2*scale,diff*scale


def _annulus(radius,invrho,method):
    r=np.broadcast_to(radius[:,None],invrho.shape).ravel()
    v=1./(M*invrho.ravel())
    inside=(r>=R_IN-.12)&(r<=R_OUT+.2)
    if method=="ncx2":
        # At high noncentrality the CDF may lose relative accuracy far outside
        # the annulus, especially when differencing the df=2 and df=4 tails.
        inside&=np.maximum(R_IN-r,r-R_OUT)<=5.*np.sqrt(v)
    if inside.all():
        p,delta=_inside(r,v,method)
    else:
        p=np.empty_like(r);delta=np.empty_like(r)
        if inside.any():p[inside],delta[inside]=_inside(r[inside],v[inside],method)
        p[~inside],delta[~inside]=_radial_scaled(r[~inside],v[~inside])
    return p.reshape(invrho.shape),delta.reshape(invrho.shape)


def _weights(radius,residual,rank,order=48,method="normal",density=False):
    distance=np.maximum(np.maximum(R_IN-radius,radius-R_OUT),0.)
    weight,invrho,offset=_sigma_rule(residual+M*distance**2,rank,order)
    p,delta=_annulus(radius,invrho,method)
    weight_p=weight*p
    weight_delta=weight*delta
    z=weight_p.sum(1)
    if not ((z>0.)&np.isfinite(z)).all():raise FloatingPointError("Unresolved annular probability")
    # tau = E[1/rho], k = E[1/rho] - E[x/rho]/xhat.
    mult=1.-weight_delta.sum(1)/z
    tau=(weight_p*invrho).sum(1)/z
    k=(weight_delta*invrho).sum(1)/z
    if not density:return mult,tau,k
    # Joint density with respect to radius and log(residual). For rank 2 there
    # is no residual coordinate and the density is with respect to radius only.
    from scipy.special import gammaln
    h=(rank-2.)/2.
    if h>0.:offset+=h*np.log(residual/(2*P))-gammaln(h)
    return mult,tau,k,2*radius*z*np.exp(offset)/((R_OUT**2-R_IN**2)*(HI-LO))


def from_stats(cy,ay,energy,view="full",order=48,batch=1024,method="normal"):
    """Evaluate the exact leading coefficient by numerical integration of the noise prior.

    method='normal' uses a transverse Gaussian quadrature for interval masses.
    method='ncx2' uses SciPy df=2/4 CDFs as a slower cross-check in the central range.
    Both use scaled radial quadrature for extreme tails.
    """
    if view not in _RANK:raise ValueError("Choose full, frame or global")
    return _readout(cy,ay,energy,_RANK[view],order,batch,method)


def _readout(cy,ay,energy,rank,order,batch,method):
    if method not in ("normal","ncx2"):raise ValueError("Choose normal or ncx2")
    if not isinstance(order,(int,np.integer)) or order<8:raise ValueError("order >= 8 required")
    if not isinstance(batch,(int,np.integer)) or batch<1:raise ValueError("batch must be positive")
    cy,ay,energy=(np.asarray(a,dtype=float) for a in (cy,ay,energy))
    if cy.ndim!=2 or cy.shape[1]!=2 or cy.shape!=ay.shape or energy.shape!=(len(cy),):
        raise ValueError("Expected cy[B,2], ay[B,2], energy[B]")
    if not all(np.isfinite(a).all() for a in (cy,ay,energy)):raise ValueError("Nonfinite statistic")
    m=np.empty_like(cy);r=np.empty_like(cy)
    for j in range(0,len(cy),batch):
        sl=slice(j,j+batch)
        x=cy[sl]/M
        rad=np.hypot(x[:,0],x[:,1])
        resid=energy[sl]-M*rad**2
        if rank==2:
            resid.fill(0.)
        elif (resid<(-2.e-6*np.maximum(1.,energy[sl]))).any():
            raise ValueError("Energy smaller than carrier energy")
        mult,tau,k=_weights(rad,np.maximum(resid,0.),rank,order,method)
        proj=x@_CA
        m[sl]=x*mult[:,None]
        r[sl]=proj*k[:,None]
        if rank!=2:
            r[sl]+=(ay[sl]-proj)*tau[:,None]
    if not np.isfinite(m).all() or not np.isfinite(r).all():raise FloatingPointError("Nonfinite factor")
    return m,r


def factors(y,view="full",order=48,batch=1024,method="normal"):
    """Return m,r [B,2] for scalar histories y[B,12,16] or y[B,192]."""
    return from_stats(*stats(y,view),view=view,order=order,batch=batch,method=method)


def with_energy(y,view="frame",order=48,batch=1024,method="normal"):
    """Bayes leading score with Qy and the extra scalar ||y||^2."""
    y=_input(y)
    cy,ay,_=stats(y,view)
    energy=np.einsum("bi,bi->b",y,y)
    return _readout(cy,ay,energy,N,order,batch,method)


@lru_cache(None)
def _linear_basis():
    basis=np.linalg.qr(np.column_stack([C,A]),mode='complete')[0]
    basis.flags.writeable=False
    return basis


def linear_factors(y,rank=4,order=48,batch=1024,method="normal"):
    """Readout for a fixed linear frontend containing C,A. Remaining columns use QR."""
    if not isinstance(rank,(int,np.integer)) or not (4<=rank<=N):
        raise ValueError("rank must be an integer in [4,192]")
    y=_input(y)
    z=y@_linear_basis()[:,:rank]
    energy=np.einsum("bi,bi->b",z,z)
    return _readout(y@C,y@A,energy,rank,order,batch,method)

def _panel_rule(cuts,order):
    cuts=np.unique(np.asarray(cuts,dtype=float))
    u,w=_legendre(order)
    span=np.diff(cuts)[:,None]
    return (cuts[:-1,None]+u*span).ravel(),(w*span).ravel()


def _moment_rule(view,n):
    """Integrate the joint law of z=||xhat|| and log D, D the projected residual energy."""
    from scipy.special import gammaincinv,gammainccinv
    s0,s1=np.sqrt(P/M)*np.array([LO,HI])
    gap=(R_OUT-R_IN)/2.
    edge=np.array([0.,2*s0,6*s0,2*s1,5*s1,gap])
    # The two omitted radial tails have combined probability <= exp(-12**2/2).
    rz,wz=_panel_rule(np.r_[R_IN+edge, R_OUT-edge,R_IN-edge,R_OUT+edge,
                            R_IN-12*s1,R_OUT+12*s1],n)
    rank=_RANK.get(view,view)
    if rank==2:return rz,np.zeros_like(rz),wz
    h=(rank-2)*.5
    lo=np.log(2*P*LO**2*gammaincinv(h,1.e-24))
    hi=np.log(2*P*HI**2*gammainccinv(h,1.e-24))
    # Resolve the narrow lower and upper shoulders of the noise prior.
    walls=np.log(2*P*h*np.array([LO**2,HI**2]))
    cuts=[lo,*walls,hi]
    ld,wd=_panel_rule(np.concatenate([np.linspace(a,b,int(np.ceil((b-a)*np.sqrt(h)/8.))+1)
                                     for a,b in zip(cuts,cuts[1:])]),n)
    return (np.repeat(rz,len(ld)),np.tile(np.exp(ld),len(rz)),
            np.multiply.outer(wz,wd).ravel())


def _moments(view,n,order=48):
    radius,residual,w=_moment_rule(view,n)
    rank=_RANK.get(view,view)
    mom=np.zeros(7)
    for j in range(0,len(w),512):
        sl=slice(j,j+512)
        z,D=radius[sl],residual[sl]
        g,tau,k,density=_weights(z,D,rank,order,density=True)
        dw=w[sl]*density
        z2=.5*z*z
        mom+=np.array([dw.sum(),dw@(z2*g*g),dw@(tau**2*D/max(1,rank-2)),
                       dw@(z2*k*k),dw@(z2*g*k),dw@tau,dw@z2])
    return dict(zip(('mass','a','b','c','d','mean_invrho','mean_z2_over_2'),mom.tolist()),
                quadrature_cells=len(w))


def _information(coef,view):
    a,b,c,d=(coef[key] for key in "abcd")
    gram=float(np.sum((_QA[view]-_QA['global'])**2))
    carrier=float(2*(a*c*np.sum(_CA**2)+d*d*np.trace(_CA@_CA)))
    residual=2*a*b*gram
    return dict(total=carrier+residual,carrier=carrier,residual=residual,
                residual_kernel_sq=gram)


def _compare_views(moments):
    full=_information(moments["full"],"full")["total"]
    out={}
    for view in _RANK:
        info=_information(moments[view],view)
        plus=_information(moments["full"],view)["total"]
        info.update(fraction=info["total"]/full,
                    loss=full-info["total"],energy_augmented=plus,
                    energy_augmented_fraction=plus/full,
                    loss_from_direction=full-plus,loss_from_scale=plus-info["total"])
        out[view]=info
    return out

def _direct_angle(cy,ay,energy,view,order=(108,80,44)):
    """Independent 3D quadrature in sigma, prior radius and polar angle.

    Does not use the log-noise rule, a chi-square CDF, Bessel functions or a
    transverse quadrature. Rotating the angle origin to xhat allows reflection.
    """
    rank=_RANK[view]
    x=cy/M
    r=np.linalg.norm(x)
    D=max(0.,energy-M*r*r) if rank>2 else 0.
    center=np.clip(r,R_IN,R_OUT)
    dist=abs(center-r)
    eff=D+M*dist*dist
    mode=np.clip(np.sqrt(eff/(P*rank)),LO,HI)
    def slope(s):
        h=s/mode
        return -rank*np.log(h)-eff/(2*P*mode**2)*(h**-2-1.)
    def trim(limit):
        near=mode
        far=limit
        if slope(far)>=-65:return far
        for _ in range(55):
            mid=.5*(near+far)
            if slope(mid)>-65:near=mid
            else:far=mid
        return far
    start,stop=trim(LO),trim(HI)
    u,w1=_legendre(order[0])
    ss=start+(stop-start)*u
    rho=P*ss[:,None]**2
    var=rho/M
    width=130*var/(np.sqrt(dist**2+130*var)+dist)
    left=np.maximum(R_IN,center-width)
    right=np.minimum(R_OUT,center+width)
    t,w2=_legendre(order[1])
    rad=left+(right-left)*t
    # Subtract the same exponent at every radius at the given sigma.
    radial=(right-left)*w2*rad*np.exp((dist**2-(rad-r)**2)/(2*var))
    k=rad*r/var
    phi=2*np.arcsin(np.sqrt(65./np.maximum(65.,2.*k)))
    a,w3=_legendre(order[2])
    theta=phi[...,None]*a
    expo=-2*k[...,None]*np.sin(theta/2.)**2
    ang=w3*np.exp(expo)
    base=w1[:,None]*np.exp(slope(ss))[:,None]*radial*phi
    mass=base*ang.sum(-1)
    z=mass.sum()
    vec=x/r if r>0 else np.zeros_like(x)
    xmass=base*rad*(ang*np.cos(theta)).sum(-1)
    m=vec*xmass.sum()/z
    tau=(mass/rho).sum()/z
    p=ay if rank>2 else x@_CA
    ans=p*tau-(vec@_CA)*((xmass/rho).sum()/z)
    return m,ans


def _draw(n,seed):
    rng=np.random.default_rng(seed)
    rad=np.sqrt(rng.uniform(.9,3.7,(n,1)))
    theta=rng.uniform(-np.pi,np.pi,n)
    x=rad*np.column_stack([np.cos(theta),-np.sin(theta)])
    sigma=rng.uniform(LO,HI,(n,1))
    return x@C.T+np.sqrt(P)*sigma*rng.standard_normal((n,N))


def _verify():
    rng=np.random.default_rng(1240000001)
    y=_draw(512,1240000000)
    # Direct fine-step recursion, including the two half kicks.
    q=np.array([1.,0.]);p=np.array([0.,1.])
    u=np.zeros(2);v=np.zeros(2)
    c,s=np.cos(OMEGA),np.sin(OMEGA)
    rc=[];ra=[]
    for t in range(2*N):
        if t%2==0:rc.append(q);ra.append(u)
        v=v-.5*q/S
        q,p=c*q+s*p,c*p-s*q
        u,v=c*u+s*v,c*v-s*u
        v=v-.5*q/S
    audit={"C_recursion_max_error":float(abs(np.array(rc)-C).max()),
           "A_recursion_max_error":float(abs(np.array(ra)-A).max())}
    assert max(audit.values())<2.e-12
    cases=[]
    for view in _RANK:
        base=stats(y,view)
        m,r=factors(y.reshape(-1,T,P),view)
        ref=factors(y,view,method="ncx2")
        more=factors(y,view,order=96,batch=97)
        flip=factors(-y,view)
        Q={"full":np.eye(N),"frame":_FRAME@_FRAME.T,"global":C@C.T/M}[view]
        qy=y@Q
        check=(qy@C,qy@A,(qy*qy).sum(1))
        data={"max_abs_stats":[float(abs(a-b).max()) for a,b in zip(base,check)],
              "max_abs_ncx2":[float(abs(a-b).max()) for a,b in zip((m,r),ref)],
              "max_abs_order96":[float(abs(a-b).max()) for a,b in zip((m,r),more)],
              "max_abs_flip":[float(abs(a+b).max()) for a,b in zip((m,r),flip)]}
        assert all(max(seq)<1.e-8 for seq in data.values())
        rad=np.array([0.,1.e-8,.2,.75,.83,.89,R_IN,R_IN+.012,
                      1.14,1.51,R_OUT-.02,R_OUT,1.987,2.12,2.14,2.7,3.])
        energy=np.array([0.,.01,100.,1.,0.,.1,.1,1.,12.,44.,200.,
                         0.,.01,.1,1.,234.,5000.])
        ang=rng.uniform(0,2*np.pi,len(rad))
        xy=rad[:,None]*np.column_stack([np.cos(ang),np.sin(ang)])
        pure=xy@C.T
        if view!="global":
            noise=rng.standard_normal(pure.shape)@(Q-C@C.T/M)
            pure+=noise*np.sqrt(energy/(noise*noise).sum(1))[:,None]
        records=np.concatenate([pure,y[:12]])
        test=stats(records,view)
        out=from_stats(*test,view=view)
        chi=from_stats(*test,view=view,method="ncx2")
        for i,(cy,ay,ss) in enumerate(zip(*test)):
            direct=_direct_angle(cy,ay,ss,view)
            err=[float(np.max(np.abs(x[i]-z))) for x,z in zip(out,direct)]
            alt=[float(np.max(np.abs(x[i]-z))) for x,z in zip(chi,direct)]
            cases.append(dict(view=view,index=i,source="edge" if i<len(rad) else "prior",
                              xhat_norm=float(np.linalg.norm(cy)/M),
                              D=float(max(0.,ss-cy@cy/M)) if view!="global" else 0.,
                              m=out[0][i].tolist(),r=out[1][i].tolist(),
                              angle_max_abs=err,ncx2_angle_max_abs=alt))
        for key in ("angle_max_abs","ncx2_angle_max_abs"):
            data[key]=np.max([c[key] for c in cases if c["view"]==view],axis=0).tolist()
        audit[view]=data
    return audit,cases

def _integrals(n):
    mom={v:_moments(v,n) for v in _RANK}
    views=_compare_views(mom)
    lin={}
    for k in (4,5,7,24,26):
        p=mom["frame"] if k==24 else _moments(k,n)
        info=_information(p,"full")
        info.update(fraction=info["total"]/views['full']['total'],moments=p)
        lin[str(k)]=info
    allmom=list(mom.values())+[a["moments"] for a in lin.values()]
    reference={"mass":1.,"mean_invrho":1./(P*LO*HI),
               "mean_z2_over_2":1.15+P*(LO**2+LO*HI+HI**2)/(3*M)}
    check={key:max(abs(z[key]-val) for z in allmom) for key,val in reference.items()}
    return dict(panel_order=n,views=views,projected_moments=mom,
                contains_C_and_A=lin,max_moment_errors=check)


def _timings():
    from time import perf_counter
    n=4096
    y=_draw(n,1240000002)
    out={}
    for view in _RANK:
        s=stats(y,view)
        for name,fn in [("stats",lambda:stats(y,view)),
                        ("from_stats",lambda:from_stats(*s,view=view)),
                        ("factors",lambda:factors(y,view))]:
            fn()
            times=[]
            for _ in range(5):
                t=perf_counter()
                fn()
                times.append((perf_counter()-t)*1.e6/n)
            out[view+"_"+name]=dict(median_us_per_node=float(np.median(times)),
                                     us_per_node=times)
    return dict(nodes_per_call=n,threads=1,results=out)


def _raw_check(ref):
    """Fresh i.i.d. pairs, with no averaging of angular directions or densities."""
    def pair(m,r):
        return (m[::2]*r[1::2]+r[::2]*m[1::2]).sum(-1)
    rows=[]
    names=["full","frame","global","frame_energy","linear4","linear7"]
    for j in range(24):
        y=_draw(2048,1240000100+j)
        f=[pair(*factors(y,v)) for v in _RANK]
        f.extend([pair(*with_energy(y,"frame")),pair(*linear_factors(y,4)),
                  pair(*linear_factors(y,7))])
        rows.append(np.column_stack(f))
    scores=np.concatenate(rows)
    info=ref["views"]
    target=[info[v]["total"] for v in _RANK]+[info["frame"]["energy_augmented"]]
    target+=[ref["contains_C_and_A"][str(k)]["total"] for k in (4,7)]
    def summary(a,truth):
        return dict(mc_mean=float(a.mean()),se=float(a.std(ddof=1)/np.sqrt(len(a))),
                    integral=truth)
    result={}
    for name,x,truth in zip(names,scores.T,target):
        result[name]=dict(information=summary(x*x,truth),
                          loss=summary((scores[:,0]-x)**2,target[0]-truth),
                          orthogonality=summary(x*(scores[:,0]-x),0.))
    return dict(independent_pairs=len(scores),results=result)


def _run():
    import json,sys,scipy
    from pathlib import Path
    root=Path(__file__).resolve().parent/"results"
    root.mkdir(exist_ok=True)
    def save(stem,result):
        path=root/("five_oracle_"+stem+".json")
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
                        encoding="utf-8")
    audit,cases=_verify()
    for view in _RANK:
        assert max(audit[view]["angle_max_abs"])<1.e-8
        assert max(audit[view]["ncx2_angle_max_abs"])<1.e-8
    y=_draw(64,1240000003)
    for source in (with_energy(y,"full"),linear_factors(y,N)):
        assert max(abs(v-w).max() for v,w in zip(source,factors(y)))<1.e-8
    save("check",dict(versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
                      seeds=[1240000000,1240000001,1240000002,1240000003],
                      audit=audit,angle_cases=cases,timing=_timings()))
    print("Posterior checks passed",audit,flush=True)
    low=_integrals(16)
    print("Coarse information",low["views"],flush=True)
    high=_integrals(22)
    maxdiff=max(abs(a["total"]-high[key][label]["total"])
                for key in ("views","contains_C_and_A")
                for label,a in low[key].items())
    assert maxdiff<.002
    assert max(high['max_moment_errors'].values())<1.e-7
    save("information",dict(fine=high,coarse=low,max_abs_change=maxdiff))
    print("Fine information",high["views"],"max change",maxdiff,flush=True)
    raw=_raw_check(high)
    save("pairs",dict(seeds=[1240000100,1240000123],**raw))
    worst=max(abs(x["mc_mean"]-x["integral"])/x["se"]
              for result in raw["results"].values() for x in result.values() if x["se"])
    print("Direct pair check, largest discrepancy in SE units",worst,flush=True)
    assert worst<6.


if __name__=="__main__":
    _run()
