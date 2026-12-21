"""Return to the original normalized 4-lag affine prediction. Only the angular readout is retrained."""
from common import *
from systems import params,noise,low_independent,low_path,deterministic,GRID
from angle_net import transform
from cost_adapt import fast,ann,scales,out
from resonance import posterior,LABELS
from gaussian import residual,loss
from exchange import CLOCK,SLOPE,TRAP
from orientation import soft
from functools import lru_cache
def simulate(n,seed,L=1,method='band',lam=1.,all_on=False):
    """L angles per independent mother state. Standard distribution includes zero coupling."""
    p=params(n,seed,False)
    if all_on:
        p['nonlinear'][:]=True
        p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)
    p['kappa']*=lam
    obs=noise(p,seed+2,12)
    w,r=low_independent(p,seed+1,.06,19 if method=='stochastic' else 11)
    init=p['q'][:,1]-1j*p['p'][:,1]
    xs=[];ys=[]
    for j in range(L):
        omega=np.array([1.,np.exp(2j*np.pi*j/L)])
        v=init*omega[1]
        p['q'][:,1]=v.real;p['p'][:,1]=-v.imag
        z=low_path(p,w*omega,r,.06,'avg')
        x=z[:,:12]+obs*omega
        if method=='stochastic':
            y=levels.F(z[:,[11+h for h in GRID]],p['sigma'][:,None,:])
        else:y=deterministic(p,z[:,11],.06,method)
        xs.append(x);ys.append(transform(x,y))
    return np.concatenate(xs),np.concatenate(ys)
def real(n,seed,stress,method='raw'):
    assert n%512==0
    rows=[levels.sample(512,seed+100*j,stress,method) for j in range(n//512)]
    x=np.concatenate([a for a,b in rows])
    y=np.concatenate([b for a,b in rows])
    return x,transform(x,y)
@lru_cache(None)
def frozen(k=0):
    with np.load(ROOT/'neural'/f'{k}_diag_band.npz') as f:
        return [f[f'arr_{i}'] for i in range(6)],float(f['scale']),scales()
def reference(x,learn=1):
    b=posterior(x,LABELS['diag'])[0]
    if learn>0:
        h=fast(x)
        for i in range(learn):
            w,c,ms=frozen(i)
            b+=c*out(ann.norm(h,ms),w)/learn
    return b
def angular(x,style='small'):
    a,b=soft(x,.08).transpose(2,0,1)
    u=a.conj()**2*b
    z=soft(u@TRAP,.15)
    v=u[:,-1]
    r=abs(x)**2
    lvl=r.mean(1)
    w1,w2=np.einsum('ntj,t->nj',r,SLOPE).T
    amp=lvl[:,0]/np.sqrt(lvl[:,1]+.1)
    w=(w2-w1)/.08
    incr=np.diff(u,axis=1)*u[:,:-1].conj()
    rate=(u@SLOPE)*z.conj()
    coh=abs(u@TRAP)**2
    # Real regression imposes reflection symmetry. All complex basis functions carry charge +/- 2.
    h=v*z
    A=[h,h*amp,h*w,1j*h*rate.imag/.1]
    if style=='tiny':A=[h,h*w]
    elif style in ('mid','rich'):
        A+=[z*z,v*v,h*w1/.06,h*lvl[:,1],v*v*amp,
            h*coh*w,1j*h*(incr.imag.mean(1)/.1)]
    if style=='rich':
        A+=[z*z*w,v*v*w,h*amp*w,h*(w**2),h*amp*amp,
          h*np.log(.01+r[:,:,1].var(1)),h*coh,1j*h*(z.conj()*v).imag,
          1j*h*((a[:,1:]*a[:,:-1].conj()).imag.mean(1)/.1)]
    q=np.column_stack(A)
    return np.column_stack([q,q.conj()])
def normal(D,y,b):
    n,d=D.shape
    A= y[:,:,0]
    u=residual(b,y)[:,:,1:]
    C=D.conj().T@D/n
    G=[];g=[]
    for j in range(4):
        R=D.conj().T@(A[:,[j]]*D)/n
        G.append(np.block([[C,R],[R.conj().T,C]]).real)
        g.append((D.conj().T@u[:,j]/n).T.real.reshape(-1))
    return np.array(G),np.array(g)
def solve(G,g,reg):
    w=np.linalg.solve(G+reg*np.eye(G.shape[-1]),g[...,None])[...,0]
    return w.reshape(4,2,-1)
def apply(D,w):
    return (D@w.reshape(8,-1).T).reshape(len(D),4,2)
def check():
    from systems import arrays
    x,y=simulate(96,180000000)
    a,m=arrays(96,180000000,'std','band')
    e=max(abs(x-a).max(),abs(y-transform(a,m)).max())
    b=reference(x)
    D=angular(x)
    M,g=normal(D,y,b)
    rng=np.random.default_rng(180000010)
    w=rng.normal(size=(4,2,D.shape[1]))*.03
    end=loss(b+apply(D,w),y)-loss(b,y)
    u=w.reshape(4,-1)
    pred=np.einsum('ti,tij,tj->t',u,M,u)-2*inner(g,u)
    d=abs(pred-end.mean(0)).max()
    h=np.exp(1j*rng.uniform(-2,2,(len(x),1,2)))
    d2=angular(x*h)
    gain=h[:,0,1]**2*h[:,0,0].conj()**4
    A,B0=np.split(D,2,axis=1)
    rot=abs(d2-np.column_stack([A*gain[:,None],B0*gain.conj()[:,None]])).max()
    inv=abs(reference(x*h)-b).max()
    z,r=simulate(96,180000000,5,lam=0.)
    off=angular(z)
    _,signal=normal(off,r,reference(z))
    err=abs(signal).max()
    print(e,d,rot,inv,err)
    assert max(e,d,rot,inv,err)<1.e-9
    record('angular_prediction_check',dict(band=e,normal=d,rotation=rot,invariant=inv,zero=err))
if __name__=='__main__':check()
