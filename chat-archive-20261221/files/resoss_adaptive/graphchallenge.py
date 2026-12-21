"""Graph challenges. Only measured null and networked records are inputs.
Use a separate seed namespace and the same standalone unobserved simulation
as replay_plan, without supplying any noise paths or graph labels to fitting.
"""
from common import *
from scipy.special import softmax, logsumexp
from scipy.stats import rankdata
from functools import lru_cache
import replay
from replay_plan import CONF,base,NTR,NTEST
from period_store import load
DT=.06
P=16
def sample(size,n,k,s,stress,free):
    chunks=[]
    for j in range(0,size,128):
        z=replay.simulate(min(128,size-j),n,k,s+10*(j//128),strength=0. if free else 1.,stress=stress,paired=False)
        chunks.append(z['real'] if free else (z['real'],z['A'][:,*np.triu_indices(n,1)]))
    if free:return np.concatenate(chunks)
    return tuple(np.concatenate(c) for c in zip(*chunks))
def observations(i,u=None,*,start=1880000000,ntr=NTR,ntest=NTEST):
    parent=1 if i==4 else i
    k,stress=CONF[parent]
    s=base(u,parent)if u is not None else start+50000*parent
    train=sample(ntr,5,k,s,stress,True)
    test,target=sample(ntest,10 if i==4 else 5,k,s+(30000 if i==4 else 10000),stress,False)
    return train,test,target
def metric(y,s):
    if y.shape!=s.shape or not np.isfinite(s).all():raise ValueError('Edge array')
    d=np.logaddexp(0.,s*(1.-2.*y))
    b=y.ravel().astype(bool)
    p=b.sum()
    auc=(rankdata(s.ravel())[b].sum()-.5*p*(p+1))/(p*(len(b)-p))
    return dict(loss=d.mean(),auc=auc,acc=np.mean(y==(s>0.)))
@lru_cache(None)
def pairs(n):
    ids=np.arange(n)
    nbr=np.array([ids[ids!=i]for i in ids])
    rev=np.array([[int(np.flatnonzero(nbr[j]==i)[0]) for j in r]for i,r in enumerate(nbr)])
    bits=((np.arange(1<<(n-1))[:,None]>>np.arange(n-1))%2).astype(float)
    return nbr,rev,bits
def bp(E,n,steps=8,*,damp=.75):
    """Binary log-potentials of all incident edge assignments, shape (b,n,2^(n-1))."""
    nbr,rev,bits=pairs(n)
    if E.shape[1:]!=(n,1<<(n-1)):raise ValueError('Bad shape')
    h=np.zeros((len(E),n,n-1))
    bits2=np.concatenate([bits,1.-bits],axis=1)
    for k in range(steps):
        p=softmax(E+h@bits.T,axis=2)@bits2
        L=np.log(np.maximum(p,1.e-30))
        u=L[...,:n-1]-L[...,n-1:]-h
        back=u[:,nbr,rev]
        h+=damp*(back-h)
    i,j=np.triu_indices(n,1)
    return (u+back)[:,i,j-1]
def observations_geom(y):
    n,N,K=y.shape[:3]
    fft=np.fft.rfft(y,axis=-1)/P
    z=fft[...,1]*np.sqrt(2.)
    noise=np.clip(np.mean(abs(fft[...,4:8])**2,axis=(-2,-1)),.00025,.05)
    radius=np.sqrt(np.maximum(abs(z)**2-noise[...,None],.04))
    da=np.angle(z[...,1:]*np.conj(z[...,:-1]))
    dr=np.diff(radius,axis=-1)
    r=.5*(radius[...,1:]+radius[...,:-1])
    phase=np.angle(z[...,:-1])+.5*da
    return dict(z=z,r=r,noise=noise,radius=radius,da=da,dr=dr,phase=phase)
def moments(y):
    """Population method of moments on unlabeled singleton recordings.
    Differences of independent sensor errors cancel from lag0+2 lag1.
    An effective random detuning is estimated from nonadjacent increments.
    """
    g=observations_geom(y)
    r=g['r'];dr=g['dr'];da=g['da'];q=g['radius'];noise=g['noise']
    def proc(x):
        return (x**2).mean()+2.*(x[...,:-1]*x[...,1:]).mean()
    k=r.shape[-1]
    # Bound influence of the polar origin on phase diffusion estimates.
    good=(r.mean(-1)>.55)
    x=np.clip(da[good],-1.3,1.3)
    dtune=((x.sum(-1)**2-(x*x).sum(-1)-2.*(x[...,1:]*x[...,:-1]).sum(-1))/((k-1)*(k-2))).mean()
    dtune=np.clip(dtune,0.,.08)
    D=np.clip(proc(dr),.0004,.025)
    spin=np.clip(proc(x)-3.*dtune-D*np.mean(1./np.maximum(r[good],.5)**2),.008,.4)
    actions=(q*q-noise[...,None]).mean()
    delta=(q[...,-1]**2-q[...,0]**2).mean()
    gamma=np.clip((2.*D-delta/k)/(2.*actions),.0005,.025)
    return dict(heat=D,spin=spin,dtune=dtune,gamma=gamma)
def inputs(g):
    b,n,k=g['r'].shape
    nbr,rev,bits=pairs(n)
    r=g['r']
    mid=np.exp(1j*g['phase'])
    reg=.03j*r[:,nbr,:]*mid[:,nbr,:]*mid[:,:,None,:].conj()
    blocks=np.concatenate([np.stack([g['dr'],r*g['da'],r,1./r],axis=2),reg.real,reg.imag],axis=2)
    return blocks.reshape(b*n,blocks.shape[2],k),bits
def tridiag(rhs,q,noise,trend=0.):
    """Return a matrix of sufficient statistics and log determinant per row."""
    u=(2./3.)*q+2.*noise[:,None]
    e=np.sqrt(q[:,1:]*q[:,:-1])/6.-noise[:,None]
    B=np.ascontiguousarray(rhs.transpose(2,0,1))
    w=B.copy()
    for j in range(1,w.shape[0]):
        r=e[:,j-1]/u[:,j-1]
        u[:,j]-=r*e[:,j-1]
        w[j]-=r[:,None]*w[j-1]
    V=0.
    for j in range(w.shape[0]):
        a=w[j]/np.sqrt(u[:,j])[:,None]
        V=V+a[...,None]*a[:,None,:]
    det=np.log(u).sum(-1)
    if trend:
        den=1./trend+V[:,1,1]
        det+=np.log(trend*den)
        V-=V[:,:,1,None]*V[:,None,1,:]/den[:,None,None]
    return V,det
def quad(V,bits,a0,a1):
    # rhs = [increments, radius, reciprocal radius, design] and signed residual y+a0*r+a1/r - X bits
    if a1 is None:
        a=np.column_stack([np.ones(len(bits)),np.full(len(bits),a0),-bits])
    else:
        a=np.column_stack([np.ones(len(bits)),np.full(len(bits),a0),np.full(len(bits),a1),-bits])
    return -.5*np.einsum('bki,ki->bk',a@V,a)
def simple(y,cal=None,ito=True):
    g=observations_geom(y)
    b,n,k=g['r'].shape
    A,bits=inputs(g)
    r=A[:,2];noise=g['noise'].ravel()
    if cal is None:
        cal=dict(heat=.004,spin=.06,dtune=.045**2,gamma=.00825)
    rad,temp,trend,drift=[cal[k]for k in ('heat','spin','dtune','gamma')]
    dr=A[:,[0,2,3,*range(4,n+3)]]
    da=A[:,[1,2,*range(n+3,2*n+2)]]
    Vr,lr=tridiag(dr,np.full_like(r,rad),noise)
    Va,la=tridiag(da,temp*r**2+rad,noise,trend)
    E=quad(Vr,bits,drift,-.5*rad if ito else 0.)+quad(Va,bits,0.,None)
    return bp(E.reshape(b,n,-1),n)
def apply(y,f,batch=64):
    return np.concatenate([f(y[i:i+batch])for i in range(0,len(y),batch)])
def run():
    tab=[]
    for i in (1,3,2,0,4):
        tr,y,lab=observations(i)
        d=moments(tr)
        print(i,d,flush=True)
        for name,cal,ito in [('fixed',None,False),('ito',None,True),('est',d,True),('noito',d,False)]:
            t=time.perf_counter()
            pred=apply(y,lambda z:simple(z,cal=cal,ito=ito))
            tab.append(dict(i=i,key=name,sec=time.perf_counter()-t,**metric(lab,pred)))
            print(name,tab[-1],flush=True)
        save('graphchallenge_base_dev',tab)
if __name__=='__main__':run()
