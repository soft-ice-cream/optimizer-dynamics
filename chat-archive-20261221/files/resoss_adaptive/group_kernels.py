"""Tests for rotation invariance. Haar averages drop out of randomization ranks."""
from common import *
from orientation import representation
from scipy.special import i0e
import torch

def offmedian(G):
    i,j=torch.triu_indices(G.shape[-1],G.shape[-1],1,device=G.device)
    v=G[:,i,j]
    # Middle two when the number of distinct pairs is even.
    a=v.median(dim=1).values
    if v.shape[-1]%2==0:a=.5*(a+v.kthvalue(v.shape[-1]//2+1,dim=1).values)
    return a[:,None,None].clamp_min(1.e-12)

def kernels(X,h,f,phase,device):
    """X: (groups,n,12,2), phase: (groups,B+1,n). Real tests, double precision."""
    X,h,f,r=[torch.as_tensor(np.ascontiguousarray(a),device=device) for a in (X,h,f,phase)]
    assert X.dtype==torch.complex128 and r.dtype==X.dtype and f.dtype==torch.float64
    g,n=h.shape
    a,b=X.unbind(-1)
    bgram=b.conj()@b.transpose(1,2)
    length=X.abs().square().sum((2,3))
    base=length[:,None,:]+length[:,:,None]-2*(a.conj()@a.transpose(1,2)).real
    # Gaussian on raw complex paths. Its Haar integral and diagonal are independent
    # of the rotations, so we return the uncentered sum for ranking only.
    s2=offmedian(base)
    base=base/(-2*s2)
    z=bgram/s2
    result=[]
    chunk=max(1,min(len(r[0]),4_500_000//(n*n*g)))
    for u in r.split(chunk,dim=1):
        z1=u.conj().unsqueeze(-1)*z[:,None]*u.unsqueeze(-2)
        A=z1.real+base[:,None]
        result.append(A.exp_().sum((-1,-2)))
    raw=torch.cat(result,1)
    out=dict(raw_gaussian=raw)
    # Other kernels are based on h(x) times a feature map of invariant coordinates.
    # Their Haar integrals vanish. Diagonal contributions are again constant.
    v=h[:,None]*r.square()
    def quad(K):
        return ((v.real@K)*v.real+(v.imag@K)*v.imag).sum(-1)
    F=f@f.transpose(1,2)
    out['harmonic_linear']=quad(F+1.)
    # Ridge-weighted sum of squared linear moments, fit only on invariant inputs.
    fx=torch.cat([torch.ones_like(f[:,:,:1]),f],dim=2)
    M=fx.transpose(1,2)@fx+n*.1*torch.eye(fx.shape[-1],dtype=f.dtype,device=f.device)
    K=fx@torch.linalg.solve(M,fx.transpose(1,2))
    out['harmonic_ridge']=quad(K)
    s=f.square().sum(-1)
    dist=(s[:,None]+s[:,:,None]-2*F).clamp_min(0.)
    width=offmedian(dist)
    for key,mul in [('narrow',.5),('gaussian',1.),('wide',2.)]:
        out['harmonic_'+key]=quad(torch.exp(-dist/(2*mul**2*width)))
    return {k:a.cpu().numpy() for k,a in out.items()}

def direct(X,h,f,r):
    """Independent formula. Explicit diagonal removal and exact Bessel mean."""
    i,j=np.triu_indices(len(h),1)
    a,b=X.transpose(2,0,1)
    base=(abs(a[i]-a[j])**2+abs(b[i])**2+abs(b[j])**2).sum(1)
    s=np.median(base)
    center=abs((b[i].conj()*b[j]).sum(1))/s
    haar=np.exp(-base/(2*s)+center)*i0e(center)
    d=((f[i]-f[j])**2).sum(1)
    z=np.column_stack([f,np.ones(len(h))])
    rK=z@np.linalg.solve(z.T@z+len(h)*.1*np.eye(z.shape[1]),z.T)
    out=[]
    for u in r:
        x=X.copy();x[:,:,1]*=u[:,None]
        A=(abs(x[i]-x[j])**2).sum((1,2))
        hh=h*u**2
        v=(hh[i].conj()*hh[j]).real
        row=dict(raw_gaussian=(np.exp(-A/(2*s))-haar).sum(),
                 harmonic_linear=(v*(1+(f[i]*f[j]).sum(1))).sum(),
                 harmonic_ridge=(v*rK[i,j]).sum())
        for key,mul in [('narrow',.5),('gaussian',1.),('wide',2.)]:
            row['harmonic_'+key]=(v*np.exp(-d/(2*mul**2*np.median(d)))).sum()
        out.append(row)
    return {key:2*np.array([row[key] for row in out]) for key in out[0]}

def validate(device):
    g=np.random.default_rng(249000200)
    X=g.normal(size=(3,64,12,2))+1j*g.normal(size=(3,64,12,2))
    h,f=representation(X.reshape(-1,12,2),kind='slim')
    h=h.reshape(3,-1);f=f.reshape(3,64,-1)
    r=np.exp(2j*np.pi*g.random((3,100,64)));r[:,0]=1.
    u=kernels(X,h,f,r,device)
    v=kernels(X,h,f,r,'cpu')
    errors=[];cross=[]
    for a in range(len(X)):
        ref=direct(X[a],h[a],f[a],r[a])
        for k,z in ref.items():
            t=u[k][a]
            errors.append(abs((t-t[0])-(z-z[0])).max())
            cross.append(abs(t-v[k][a]).max())
            assert np.array_equal(t>=t[0],z>=z[0])
    assert max(cross+errors)<1.e-8
    check=dict(direct=max(errors),device_error=max(cross),device=device,
        torch=str(torch.__version__),seed=249000200,gpu=torch.cuda.get_device_name() if device=='cuda' else None)
    record('kernel_check',check)
    print(check)
if __name__=='__main__':validate('cuda' if torch.cuda.is_available() else 'cpu')
