"""A pathwise Gaussian increment proxy in radial and tangential coordinates with random clocks.
The statistic is the Fourier coefficient of this proxy along one group orbit.
"""
from orientation import *
from modal_likelihood import times
from functools import lru_cache
from scipy.special import expit, logsumexp
def prepare(x,eps):
    a=abs(x)
    z=hs.harmonic(x,2)
    center=z@TRAP
    center=np.where(abs(center)>1.e-10,hs.unit(center),z[:,0])
    u=z*center.conj()[:,None]
    u=.5*(u[:,1:]+u[:,:-1])
    # Midpoint radii and two Cartesian fields in the local polar basis.
    r=.5*(a[:,1:]+a[:,:-1])
    q=.1375*.465*eps
    diff=np.diff(a,axis=1)
    v=np.clip(.8*((np.diff(diff,axis=1)**2).mean(1)-2*q)/6.+.2*(.018**2+.018*.16+.16**2)/3.,.018**2,.16**2)
    eig,U=times(eps)
    R=np.maximum(r.mean(1),.2)
    var=q+v[:,None,:]*eig[None,:,None]
    phase=np.angle(x[:,1:]*x[:,:-1].conj())
    ra,rb=r.transpose(2,0,1)
    A=np.stack([ra*rb,.5*ra*ra],axis=-1)/np.sqrt(2.)
    # columns = residual, cos(beta), sin(beta). beta is the unknown central slow angle.
    y=diff+.1375*eps*r
    w=u[:,:,None]
    rad=A*np.array([-1.,1.])
    def remap(a):return np.einsum('ntjp,ti->nijp',a,U)
    B=remap(np.stack([y,rad*w.imag,rad*w.real],-1))
    G=np.einsum('nijp,nijq->npq',B,B/var[:,:,:,None])
    p=A/np.maximum(.2,r)
    rot=remap(np.stack([phase,p*w.real,-p*w.imag],-1))
    # Alternative lift when the clock is shared.
    y1=phase[:,:,0]
    y2=2*y1+np.angle(np.exp(1j*(phase[:,:,1]-2*y1)))
    alt=rot.copy();alt[:,:,1,0]=y2@U
    return center,G,rot,alt,var/(R[:,None,:]**2),U.sum(0)
def angle_metric(B,var,eps,rho,speed,ones):
    c=speed**2*eps
    s=var[:,:,0]+c
    t=var[:,:,1]+4*c
    r=2*c*rho
    den=s*t-r*r
    A=B[:,:,0,:];D=B[:,:,1,:]
    u=(A*t[:,:,None]-D*r)/den[:,:,None]
    v=(D*s[:,:,None]-A*r)/den[:,:,None]
    G=np.einsum('nip,niq->npq',A,u)+np.einsum('nip,niq->npq',D,v)
    # Marginalize a static zero-mean Gaussian detuning with the correct prior variance.
    k=(1.3*eps)**2/3.
    L=np.einsum('nip,i->np',v,ones)
    h=1.+k*((s/den)@(ones**2))
    G-=k*L[:,:,None]*L[:,None,:]/h[:,None,None]
    logdet=np.log(den).sum(1)+np.log(h)
    return G,logdet
def components(x,eps,points=3):
    center,rad,a,b,var,v=prepare(x,eps)
    s,w=np.polynomial.legendre.leggauss(points)
    out=[]
    for rho in (0,1):
        R=b if rho else a
        for z,p in zip(1.125+.625*s,w/2):
            G,d=angle_metric(R,var,eps,rho,z,v)
            log=np.log(p)-.5*(G[:,0,0]+d)
            out.append((rho,log,G))
    return center,rad,out
@lru_cache(None)
def angles(points):
    beta=2*np.pi*np.arange(points)/points
    return np.stack([np.cos(beta),np.sin(beta)]),np.exp(-2j*beta)
def reduce_cells(comp,mode='mean',phase=1.,radial=1.):
    # Return one or two Gaussian approximations with clock amplitude marginalized under H0.
    h,R,parts=comp
    groups={'mean':[(0,1)],'split':[(0,),(1,)],'individual':[(0,)],'common':[(1,)]}[mode]
    q=[]
    for sel in groups:
        vals=[v for v in parts if v[0] in sel]
        a=np.stack([v[1] for v in vals],1)
        log=logsumexp(a,axis=1)
        w=np.exp(a-log[:,None])
        D=sum(u[:,None,None]*v[2] for u,v in zip(w.T,vals))
        q.append((log,phase*D+radial*R))
    return h,q
def project_cells(cells,eps,lam,points=4,directions=24,temp=1.):
    h,components=cells
    z,w=np.polynomial.legendre.leggauss(points)
    k=eps*lam*(.62+.34*z)
    u,c=angles(directions)
    # Mix clock types by their null posterior, update by the angular likelihood.
    base=maxlog=np.maximum.reduce([log for log,g in components])
    amp=0.
    den=0.
    for log,G in components:
        a=G[:,0,1:]@u
        b=np.einsum('ndm,md->nd',u.T@G[:,1:,1:],u)
        for x,p in zip(k,w/2):
            L=(x*a-.5*x*x*b)/temp+(log-base+np.log(p))[:,None]
            val=np.exp(np.clip(L,-710.,500.))
            amp=amp+val@c;den=den+val.sum(1)
    return h**2*amp/np.maximum(den,1.e-280)
def weak(cells,eps,lam):
    h,components=cells
    s=logsumexp(np.stack([log for log,G in components]),axis=0)
    v=0.
    for log,G in components:
        w=G[:,0,1]-1j*G[:,0,2]
        D=G[:,1,1]-G[:,2,2]-2j*G[:,1,2]
        v+=np.exp(log-s)*(w*w-D)
    return (eps*lam)**2*(.28**2+.28*.96+.96**2)/24*h*h*v
def score(x,eps,lam,mode='split',temp=1.,points=3):
    return project_cells(reduce_cells(components(x,eps,points),mode),eps,lam,temp=temp)
def verify():
    x=paths(32,600000000,.06,1.,'raw')[:,0]
    g=np.random.default_rng(600000080)
    rot=np.exp(1j*g.normal(size=(len(x),1,2)))
    phase=(rot[:,0,1]*rot[:,0,0].conj()**2)**2
    a=score(x,.06,.5)
    b=score(x*rot,.06,.5)
    e=abs(b-phase*a).max()
    p=prepare(x,.06)
    h,G,R,S,var,ones=p
    errs=[]
    # Independent dense 22x22 inverse in the transformed time coordinates.
    for rho,V in zip((0,1),(R,S)):
        M,d=angle_metric(V,var,.06,rho,1.25,ones)
        for j in (0,5,10):
            A=np.kron(np.eye(11),.06*1.25**2*np.array([[1.,rho*2.],[rho*2.,4.]]))
            A+=np.diag(var[j].ravel())
            v=np.kron(ones,[0.,1.])
            A+=(1.3*.06)**2/3.*np.outer(v,v)
            H=V[j].reshape(-1,3)
            errs.extend([abs(M[j]-H.T@np.linalg.solve(A,H)).max(),abs(d[j]-np.linalg.slogdet(A)[1])])
    q=reduce_cells(components(x,.06),'split')
    s=weak(q,.06,1.)
    def t(z):return project_cells(q,.06,z)/(z*z)
    d=abs((4*t(.001)-t(.002))/3.-s).max()
    check=dict(equivariance=e,dense=max(errs),local=d)
    print(check)
    assert max(check.values())<1.e-7
    record('clock_projection_check',check)
if __name__=='__main__':verify()
