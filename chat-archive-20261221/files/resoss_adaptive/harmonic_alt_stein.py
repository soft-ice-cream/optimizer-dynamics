"""Classical displacement score matching. Only uncoupled observed waveforms enter fit."""
from common import np,save,record
import harmonic_alt as ha
import harmonic_alt_fit as hf
def transport(y,exact=False,variant='transport'):
    """Keep the observed inter-cycle phases during an external momentum kick."""
    y=ha.samples(y)
    p=np.exp(1j*ha.W*np.arange(ha.P))
    z=y.reshape(-1,ha.T,ha.P)@p.conj()
    v=np.divide(z,abs(z),out=np.ones_like(z),where=abs(z)>1.e-12)
    if variant=='chirp':
        k=np.arange(ha.T)-(ha.T-1)/2.
        X=np.column_stack((np.ones_like(k),k,k*k))
        q=np.linalg.qr(X)[0]
        v=np.exp(1j*((np.unwrap(np.angle(v),axis=1)@q)@q.T))
    if variant in ('slope','lag1'):
        k=np.arange(ha.T)-(ha.T-1)/2.
        if variant=='slope':
            a=np.unwrap(np.angle(v),axis=1)@k/(k@k)
        else:
            a=np.angle(np.sum(z[:,1:]*z[:,:-1].conj(),1))
        v=np.exp(1j*np.outer(a,k))
    t=v*(np.cumsum(v.conj(),1)-v.conj())
    if variant=='shuffled':t=np.roll(t,1,0)
    elif variant=='mean':t=t.mean(0,keepdims=True)
    elif variant=='magnitude':t=abs(t)
    elif variant=='conjugate':t=t.conj()
    elif variant not in ('transport','transport_full','slope','lag1','chirp'):raise ValueError(variant)
    u=t[:,:,None]+np.arange(ha.P)/ha.P
    b=(p*u).reshape(-1,ha.N)
    Q=.5*np.stack((-b.imag,b.real),2)
    if exact:
        # Exact micro-step sine summation under the same piecewise phase model.
        Q[:,:,0]+=(p*(v*v[:,:1].conj()-1)[:,:,None]).imag.reshape(-1,ha.N)/(2*ha.S)
        Q[:,:,1]-=ha.C[:,1]/(2*ha.S*np.tan(ha.W/2))
    return Q

def shift(eps,mode,y=None):
    if mode=='derivative':return ha.CD/ha.S
    if mode=='physical':return ha.A
    if mode=='residual':return ha.Z
    if mode in ('transport','transport_full','mean','shuffled','magnitude','conjugate','slope','lag1','chirp'):
        return transport(y,mode=='transport_full',mode)
    if mode=='moment':
        D,G,B,O=ha.discrete(eps)
        v=G[:,::2]@ha.C
        return B[::2]@v@np.linalg.inv((ha.C.T@v[::2])/hf.M)
    raise ValueError(mode)

def raw(y,eps,energy='raw',kernel='linear'):
    return hf.encoder(y,eps,kernel,energy)

def features(z):
    x=z[:,:2];d=z[:,2:4]
    amp=np.maximum(ha._power(x),1.e-14)**.5
    u=x/amp[:,None]
    v=hf._phase(u)
    p,q=hf._dot(u,d),hf._dot(v,d)
    a=np.column_stack((amp,p,q))
    if z.shape[1]>4:
        a=np.column_stack((a,np.log(np.maximum(z[:,4]-hf.M*amp**2,1.e-8))))
    return x,u,v,a

def basis(z,m):
    x,u,v,a=features(z)
    v0=np.clip((a-m['mean'])/m['std'],-m['clip'],m['clip'])
    h=hf.terms(v0,m['degree'])
    if 'center' not in m:
        m['center']=h.mean(0)
        m['sd']=np.maximum(h.std(0),.02)
    return x,u,v,np.column_stack((np.ones(len(z)),(h-m['center'])/m['sd']))

def fit(y,eps,mode='derivative',energy='raw',degree=3,ridge=.01,kernel='linear',
        clip=5.,step=1.e-6,direction=None):
    y=ha.samples(y)
    z=raw(y,eps,energy,kernel)
    a=features(z)[-1]
    m=dict(eps=eps,mode=mode,energy=energy,kernel=kernel,degree=degree,
           mean=a.mean(0),std=np.maximum(a.std(0),.01),clip=clip)
    x,u,v,h=basis(z,m)
    A=shift(eps,mode,y) if direction is None else direction
    rhs=0.
    for k in range(2):
        for sign in (-1.,1.):
            z0=raw(y+(sign*step)*A[...,k],eps,energy,kernel)
            _,u,v,h0=basis(z0,m)
            rhs=rhs+sign*(h0.T@np.column_stack((u[:,k],v[:,k])))
    m['w']=np.linalg.solve(h.T@h+len(y)*ridge*np.eye(h.shape[1]),rhs/(2.*step))
    return m

def apply(z,m):
    x,u,v,h=basis(z,m)
    r=h@m['w']
    return x,r[:,:1]*u+r[:,1:]*v

def predict(y,m):
    return apply(raw(y,m['eps'],m['energy'],m['kernel']),m)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:(a.item() if a.ndim==0 else a) for k,a in f.items()}

def study():
    rows=[]
    for j,eps in enumerate(hf.EPS):
        y,d=hf.data(j)
        truth=d['sm'],d['su']/eps
        for mode in ('derivative','residual','physical','moment','transport','transport_full'):
            for energy in ('raw','phase','none'):
                for degree in (2,3,4):
                    for ridge in (.01,.1):
                        m=fit(y['y'],eps,mode,energy,degree,ridge)
                        p=predict(d['y'],m)
                        rows.append(dict(eps=eps,mode=mode,energy=energy,degree=degree,ridge=ridge,
                                         ncoef=m['w'].size,**hf.efficiency(p,truth)))
                print(eps,mode,energy,[round(r['signed'],2) for r in rows[-6:]],flush=True)
        save('harmonic_alt_stein_dev',rows)

if __name__=='__main__':study()
