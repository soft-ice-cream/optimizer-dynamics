"""Development-only polynomial readout of five classical real summaries.

No graph labels. The optional regression consumes uncoupled smoothed labels
only, with exactly the same node budget and training targets as five_net.py.
"""
from common import np,save,record,time,ROOT
import harmonic_alt as ha
import five_oracle as fo
import node_calibration as nc
from functools import lru_cache
from itertools import combinations_with_replacement
from scipy.special import log_ndtr

RH=.1375*.465
SPEED=(.5**2+.5*1.75+1.75**2)/3.
R0,R1=np.sqrt([.9,3.7])
EPS=(.06,.00375)
M=ha.N/2.

@lru_cache(None)
def basis(kernel):
    t=ha.T0
    if kernel=='split':g=np.sign(t)
    elif kernel=='linear':g=t
    elif kernel.startswith('end'):
        gamma=float(kernel[3:])
        g=np.sinh(gamma*t/max(t))
    else:raise ValueError(kernel)
    W=g[:,None]*ha.C
    W-=ha.C@((ha.C.T@W)/M)
    W=W@np.linalg.inv((t[:,None]*ha.C).T@W)
    # Exact variance prefactor for an isotropic rotating Brownian envelope.
    kernels=W[:,:,None]*ha.C[:,None,:]
    prefix=np.cumsum(kernels[::-1],0)
    qnorm=.5*np.sum(prefix[:-1]**2)/ha.P
    noise=.5*np.sum(W**2)
    return W,qnorm,noise

def encoder(y,eps,kernel='linear',energy='raw'):
    y=ha.samples(y)
    W,_,_=basis(kernel)
    x=y@ha.C/M
    d=y@W
    total=ha._power(y)
    if energy=='raw':e=total
    elif energy=='phase':e=ha._power(y@ha.FRAME)
    elif energy=='high':e=total-ha._power(y@ha.FRAME)
    elif energy=='gls':e=np.einsum('bi,bi->b',y@ha.quadratic(eps,'gls')[0],y)
    elif energy=='both':e=np.column_stack((total,total-ha._power(y@ha.FRAME)))
    elif energy=='none':return np.column_stack((x,d))
    else:raise ValueError(energy)
    return np.column_stack((x,d,e))

def _dot(a,b):return np.einsum('bi,bi->b',a,b)
def _phase(u):return np.column_stack((-u[:,1],u[:,0]))

def representation(z,eps,kernel='linear',energy='raw',model='physical'):
    x,d=z[:,:2],z[:,2:4]
    _,qnorm,noise=basis(kernel)
    amp=np.maximum(ha._power(x),1.e-16)**.5
    u=x/amp[:,None]
    v=_phase(u)
    p=_dot(u,d)
    q=_dot(v,d)
    def guard(x):return np.maximum(1.e-6,x)
    def bound(x):return np.clip(x,ha.P*ha.SIG_LO**2,ha.P*ha.SIG_HI**2)
    if energy in ('raw','phase','both'):
        count=2*ha.T if energy=='phase' else ha.N
        res=guard((z[:,4]-M*amp**2)/(count-2))
        rho=bound(res) if energy=='raw' else bound(res if energy=='both' else res*.85)
    elif energy=='none':
        rho=res=np.full(len(z),ha.NOISE)
    elif energy=='high':
        res=guard(z[:,4]/(ha.N-2*ha.T))
        rho=bound(res)
    elif energy=='gls':
        res=guard(z[:,4])
        rho=bound(res-ha.quadratic(eps,'gls')[1])
    if energy=='both':
        rho=bound(z[:,5]/(ha.N-2*ha.T))
    if model=='raw':
        sr=np.ones_like(amp);sa=sr;sm=sr
        a=np.column_stack((amp,p,q,np.log(res)))
    else:
        # Normalize by expected endpoint noise and integrated Brownian response.
        sr=np.sqrt(2.*RH*eps*qnorm+rho*noise)
        sa=np.sqrt(sr**2+(SPEED*eps*qnorm+1.3**2*eps**2/3.)*amp**2)
        sm=np.sqrt(rho/M)
        if model=='simple':
            a=np.column_stack((amp,p/sr,q/sa,np.log(res)))
        else:
            sigma=np.sqrt(sm**2+2.*RH*eps*ha.T/3.)
            def mills(x):return np.exp(-.5*x*x-.5*np.log(2.*np.pi)-log_ndtr(x))
            a=np.column_stack((amp,p/sr,q/sa,np.log(res),
                  mills((amp-R0)/sigma),mills((R1-amp)/sigma)))
            if model=='axis':a=np.column_stack((a,u[:,0]**2-u[:,1]**2,2*u[:,0]*u[:,1]))
            if energy=='both':a=np.column_stack((a,np.log(rho)))
    scales=np.column_stack((1./sm,1./sm,2.*sa,2.*sr))
    return x,u,v,scales,a

def training_targets(d,eps):
    return d['sm']@ha.V/(ha.L/2.),d['su']@ha.V/eps

def local(m,r,x,u,v,scales):
    return np.column_stack((_dot(m-x,u),_dot(m-x,v),_dot(r,u),_dot(r,v)))*scales

def globalize(a,x,u,v,scales):
    t=a/scales
    return x+t[:,0,None]*u+t[:,1,None]*v,t[:,2,None]*u+t[:,3,None]*v

@lru_cache(None)
def powers(n,d):
    return tuple(np.array(list(combinations_with_replacement(range(n),k)),int) for k in range(2,d+1))

def terms(v,degree):
    columns=[v]
    for t in powers(v.shape[1],degree):
        w=v[:,t[:,0]]
        for j in range(1,t.shape[1]):w=w*v[:,t[:,j]]
        columns.append(w)
    return np.column_stack(columns)

def fit(z,target,eps,kernel='linear',energy='raw',model='physical',degree=3,ridge=.03):
    x,u,v,s,a=representation(z,eps,kernel,energy,model)
    y=local(*target,x,u,v,s)
    mu=a.mean(0);sd=np.maximum(a.std(0),.01)
    h=terms(np.clip((a-mu)/sd,-4.,4.),degree)
    center=h.mean(0);std=np.maximum(h.std(0),.01)
    h=(h-center)/std
    w=np.linalg.solve(h.T@h+len(h)*ridge*np.eye(h.shape[1]),h.T@(y-y.mean(0)))
    return dict(eps=eps,kernel=kernel,energy=energy,model=model,degree=degree,
                mu=mu,sd=sd,center=center,std=std,w=w,b=y.mean(0))

def apply(z,f):
    x,u,v,s,a=representation(z,f['eps'],f['kernel'],f['energy'],f['model'])
    h=terms(np.clip((a-f['mu'])/f['sd'],-4.,4.),f['degree'])
    h=(h-f['center'])/f['std']
    return globalize(h@f['w']+f['b'],x,u,v,s)

def efficiency(a,truth):
    v=nc.even_dot(a,a);c=nc.even_dot(a,truth)
    return dict(var=v,cross=c,scale=c/v,signed=np.sign(c)*c*c/v,mse_part=v-2.*c)

def data(i,size=4096):
    eps=EPS[i]
    train=nc.singletons(size,1360100000+i*10000,eps,smoothed=True)
    dev=nc.singletons(size,1360200000+i*10000,eps,smoothed=True)
    return train,dev

def study():
    rows=[]
    for i,eps in enumerate(EPS):
        train,d=data(i)
        truth=d['sm'],d['su']/eps
        target=training_targets(train,eps)
        for kernel in ('linear','end2','end4','end8','split'):
            for energy in ('raw','high','gls','none','phase','both'):
                a=encoder(train['y'],eps,kernel,energy);b=encoder(d['y'],eps,kernel,energy)
                for model,degree,ridge in (('raw',3,.01),('simple',3,.01),('physical',2,.01),
                                            ('physical',3,.03),('physical',3,.003),('axis',3,.03)):
                    f=fit(a,target,eps,kernel,energy,model,degree,ridge)
                    v=apply(b,f)
                    rows.append(dict(eps=eps,kernel=kernel,energy=energy,width=a.shape[1],model=model,
                               degree=degree,ridge=ridge,ncoef=f['w'].size+4,**efficiency(v,truth)))
            seq=[r for r in rows if r['eps']==eps and r['kernel']==kernel]
            print(eps,kernel,[(en,round(max(r['signed'] for r in seq if r['energy']==en),1))
                for en in ('raw','high','gls','none','phase','both')],flush=True)
            save('harmonic_alt_ridge_dev',rows)
        print('base',eps,[round(r['signed'],1) for r in rows if r['eps']==eps and r['kernel']=='linear'
                          and r['energy']=='raw'])
        
if __name__=='__main__':study()
