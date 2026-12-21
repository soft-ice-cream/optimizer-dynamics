"""Integrate posterior moment supervision conditionally on a single latent trajectory."""
from rbtheta import *
from posterior_net import analytic_coeff
from scipy.special import ndtr
RBSTORE=ROOT/'rb_cache'
def teacher_law(data,m,y,tau=TAU):
    """Working local radial/angular Gaussian likelihood using privileged *static*
    quantities and measured signals. Only for choosing the control, never deployed.
    """
    n,T=y.shape[:2]
    diff=tau/T
    q,p,F,G,det,nu,sig=data[:7]
    pair=mask(data)
    # First anchor uses known initial state. Average of Brownian levels has
    # marginal variance h/3 for the first anchor, then 2h/3 and near h/6.
    z=np.concatenate([((q-1j*p)/np.sqrt(2.))[:,None,:],y],axis=1).transpose(0,2,1)
    radius=abs(z)
    da=np.angle(z[:,:,1:]*z[:,:,:-1].conj())
    r=np.maximum(.2,.5*(radius[:,:,:-1]+radius[:,:,1:]))
    phase=np.angle(z[:,:,:-1])+.5*da
    psi=phase[:,1]-m*phase[:,0]
    heat=G*F
    c=2.**(-.5*(m+1))
    amp=np.stack([c*m*r[:,0]**(m-1)*r[:,1],c*r[:,0]**m],axis=1)
    length=np.full(T,diff);length[0]*=.5
    f=amp*np.sin(psi[:,None])*length
    f[:,0]*=-1.
    h=amp*np.cos(psi[:,None])*length
    a=np.diff(radius,axis=-1)+length*(G[:,:,None]*r-.5*heat[:,:,None]/r)
    b=r*(da-length*det[:,:,None])
    I=np.eye(T);L=np.eye(T,k=1)+np.eye(T,k=-1)
    W=diff*((2./3.)*I+L/6.)
    W[0,0]*=.5
    A=2.*I-L;A[0,0]=1.
    Q=heat[:,:,None,None]*W+sig[:,:,None,None]**2*A
    radial=np.linalg.solve(Q,f[...,None])[...,0]
    s=(radial*a).sum((1,2))
    d=(radial*f).sum((1,2))
    C=nu[:,:,None]*r
    U=Q+C[:,:,:,None]*W*C[:,:,None,:]
    B=pair[:,None,None]*C[:,0,:,None]*W*C[:,1,None,:]
    V=np.concatenate([np.concatenate([U[:,0],B],-1),np.concatenate([B.swapaxes(-1,-2),U[:,1]],-1)],-2)
    tang=np.linalg.solve(V,h.reshape(n,-1,1)).reshape(n,2,T)
    s+=(tang*b).sum((1,2))
    d+=(tang*h).sum((1,2))
    if not np.all(d>0.):raise ArithmeticError('Invalid teacher curvature')
    return np.column_stack([s,-d,np.zeros(n)])
def conditional_gate(approx,energy,k=6,amp=AMP,nodes=24):
    """Optimal gate in a working model with quadratic log density and
    expected total curvature supplied by an energy proxy. No need for
    the approximate posterior to be the true posterior for validity.
    """
    t,w=posterior(approx,amp,nodes)
    P,Q=polynomials(t,k)
    j=np.arange(1,k+1)
    dP=Q*(j*(j+1))/(1.-t[...,None]**2)
    def dot(a,b):return a.swapaxes(-1,-2)@(w[...,None]*b)
    D=dot(dP,Q)
    V=dot(P,P)+amp**2*energy[:,None,None]*dot(Q,Q)
    return np.linalg.solve(V,D.swapaxes(1,2)).swapaxes(1,2)
def make_labels(data,m,theta,k=6,amp=AMP,order=40):
    y,cf=chart(data,m,theta)
    P,Q=polynomials(theta/amp,k)
    base,delta,err=terms(cf['path'],cf['fc'],k,amp,order)
    if abs(err).max()>1.e-6:raise ArithmeticError('Path posterior did not resolve')
    energy=proxies(data,m)['energy']
    aux=teacher_law(data,m,y)
    score=values(cf['fc'],theta)
    corr=amp*score[:,None]*Q-P
    B=conditional_gate(aux,np.maximum(-aux[:,1],energy),k=k,amp=amp)
    apply=lambda x:(B@x[...,None])[...,0]
    keys=dict(hard=P,rb=base,prior=project(P,corr,energy,amp),rbprior=project(base,delta,energy,amp),
             local=P+apply(corr),rblocal=base+apply(delta),
             nonlinear=base+delta,teacher=posterior_mean(aux,k),rbheat=heat_label(cf,base,k,energy))
    return y,keys,dict(fc=score,energy=energy,dh=aux[:,0],dj=-aux[:,1],raw=values(cf['path'],theta),
                       H=cf['path'][:,0],D=-cf['path'][:,1],L0=cf['fc'][:,0],L1=cf['fc'][:,1],L2=cf['fc'][:,2])
def heat_label(cf,base,k,energy):
    _,diff,_=terms(cf['path'],cf['force'],k)
    return project(base,diff,energy)
def posterior_mean(c,k=6):
    t,w=posterior(c)
    return np.einsum('nt,ntj->nj',w,polynomials(t,k)[0])
def batch(n,m,seed,fit=True):
    bags=[]
    for j in range(0,n,256):
        b=min(n-j,256)
        data=draws(b,12,m,seed+j//256)
        z=np.random.default_rng(seed+1000+j//256).standard_normal(b)
        theta,r=coupling(z)
        if fit:
            y,lab,hidden=make_labels(data,m,theta)
            src={'label_'+k:v for k,v in lab.items()}
            src.update(hidden)
        else:
            y=simulate(data,m,theta)[0]
            src={}
        src.update(z=z,jac=r,theta=theta,obs=y)
        bags.append(src)
    d={k:np.concatenate([a[k]for a in bags])for k in bags[0]}
    d.update(m=m,seed=seed,amp=AMP,y=pr.features(d.pop('obs'),m))
    return d
def dev(m,u):return RBSTORE/f'rbd_{m}_{u}.npz'
def run():
    for m in (3,2,1):
        origin=1751000000+m*200000
        for u in (-1,0,1,2,3):
            path=dev(m,u)
            if path.exists():continue
            start=time.perf_counter()
            d=batch(8192 if u<0 else 2048,m,origin+10000*(u+1),fit=u>=0)
            dump(path,d)
            print(m,u,round(time.perf_counter()-start,2),{k:round(float(np.mean(v[:,0]**2)),5)for k,v in d.items()if k.startswith('label')},flush=True)
if __name__=='__main__':run()
