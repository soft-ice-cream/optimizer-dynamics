"""Stein-corrected variance allocation for scalar posterior diffusion training."""
from common import *
from scipy.special import erf,roots_hermitenorm
from functools import lru_cache
AMP=.8
def coupling(z,amp=AMP):
    z=np.asarray(z)
    return amp*erf(z/np.sqrt(2.)),amp*np.sqrt(2./np.pi)*np.exp(-.5*z*z)
def basis(v,k):
    out=np.empty(v.shape+(k+1,))
    out[...,0]=1.
    if k:out[...,1]=v
    for j in range(1,k):
        out[...,j+1]=(v*out[...,j]-np.sqrt(j)*out[...,j-1])/np.sqrt(j+1)
    return out
@lru_cache(None)
def normal_quad(order):
    x,w=roots_hermitenorm(order)
    return x,w/np.sqrt(2.*np.pi)
def coefficients(x,a,s,energy,degree=3,amp=AMP):
    """Hermite Galerkin solution for M(z,chi)=energy(chi)*r'(z)^2.
    x and the side information are fixed when differentiating the gate.
    """
    x,a,s,energy=np.broadcast_arrays(x,a,s,energy)
    if np.min(energy)<0. or not (np.isfinite(energy).all()and 0<=degree<=12):
        raise ValueError('Invalid energy or degree')
    # Multiplying standard normal density by exp(-(a*x+s*v)^2)
    # leaves a Gaussian density times this factor. Polynomial is then exact.
    D=1.+2.*s*s
    factor=(amp**2*2./np.pi)*s*s*energy*np.exp(-(a*x)**2/D)/np.sqrt(D)
    if degree==0:return (1./(1.+factor))[...,None]
    points,weights=normal_quad(degree+1)
    mid=-2.*s*a*x/D
    nodes=mid[...,None]+points/np.sqrt(D[...,None])
    vals=basis(nodes,degree)
    gram=np.swapaxes(vals,-1,-2)@(weights[:,None]*vals)
    system=gram*factor[...,None,None]+np.diag(np.arange(1,degree+2))
    rhs=np.zeros(x.shape+(degree+1,1));rhs[...,0,0]=1.
    return np.linalg.solve(system,rhs)[...,0]
def evaluate(v,coef,bounded=True):
    deg=coef.shape[-1]-1
    h=basis(np.asarray(v),deg)
    b=np.sum(h*coef,axis=-1)
    db=np.sum(h[...,:-1]*(np.sqrt(np.arange(1,deg+1))*coef[...,1:]),axis=-1)
    if bounded:
        db=np.where((b>0.)&(b<1.),db,0.)
        b=np.clip(b,0.,1.)
    return b,db
def adaptive(x,v,a,s,energy,degree=3,amp=AMP,bounded=True):
    return evaluate(v,coefficients(x,a,s,energy,degree=degree,amp=amp),bounded)
def mix(v,s,score,b,db):
    return (1.-b)*v+db+s*b*score
def cross_mean(value,folds=4):
    n=len(value)
    if n<folds:raise ValueError('Not enough records')
    idx=np.arange(n)%folds
    return np.array([np.mean(value[idx!=i])for i in range(folds)])[idx]
def time_gate(s,moment):
    return 1./(1.+s*s*moment)
def check():
    # Gaussian conjugate observation y=z+noise; the posterior velocity is
    # available in closed form. Arbitrary positive proxy energy is valid.
    from scipy.special import logsumexp
    nodes,w=normal_quad(160)
    obs=[]
    for t in (.02,.64,1.24,1.56):
        a=np.sin(t);s=np.cos(t)
        for x,y,r in ((-.7,.98,.6),(1.4,-.5,1.15)):
            truth=s*(y-a*x)/(s*s+r*r)
            z=a*x+s*nodes;latent=(y-z)/r**2
            wt=w*np.exp(-.5*(y-z)**2/(r*r))
            wt/=wt.sum()
            for deg in (0,1,2,4):
                co=coefficients(x,a,s,6.,deg)
                b,g=evaluate(nodes,co,bounded=False)
                tare=mix(nodes,s,latent,b,g)
                got=wt@tare
                naive=wt@(tare-g)
                H=basis(nodes,deg)
                _,jac=coupling(z)
                M=6.*jac**2
                gram=np.diag(np.arange(1,deg+2))+s*s*(H.T*(w*M))@H
                projection=abs(gram@co-np.eye(deg+1)[0]).max()
                # Artificial unbiased score with heteroscedastic M. Compare
                # integrated residual variance calculated in two independent ways.
                fun=w@(((1-b)*nodes+g)**2+s*s*b*b*M)
                obs.append(dict(t=t,x=x,y=y,degree=deg,truth=truth,error=abs(got-truth),
                        missing=abs(naive-truth),matrix_error=projection,energy=fun,energy_error=abs(fun-1+co[0])))
    assert max(max(z['error'],z['matrix_error'],z['energy_error'])for z in obs)<1.e-9
    assert max(z['missing']for z in obs)>.01
    for i in range(0,len(obs),4):assert np.max(np.diff([z['energy'] for z in obs[i:i+4]]))<1.e-9
    save('posterior_gate_check',obs)
    print({key:max(z[key]for z in obs)for key in ('error','matrix_error','energy_error','missing')})
if __name__=='__main__':check()
