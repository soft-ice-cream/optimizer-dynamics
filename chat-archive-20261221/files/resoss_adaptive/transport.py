"""Learn a multi-period response from uncoupled histories by differentiating the readout.
Training targets are directional derivatives along the rotating-frame force response.
"""
from common import *
from functools import lru_cache
import node_physics as phy, node_features as nf
from node_graph import column
from node_calibration import even_dot
P,S=phy.P,phy.S
GAMMA=.1375
HEAT=.1375*.465
def carrier(y):
    return y@nf.basis(P)
def unit(z,floor=1.e-4):
    return z/np.maximum(abs(z),floor)
def tr(X):
    return X.swapaxes(-2,-1)
def variables(z,eps):
    r=np.maximum(abs(z),.1)
    v=unit(z,.1)
    d=z[:,1:]-z[:,:-1]
    e=unit(z[:,1:]+z[:,:-1],.24)
    delta=np.angle(z[:,1:]*z[:,:-1].conj())
    l=d*e.conj()
    mid=(r[:,1:]+r[:,:-1])*.5
    return r,v,d,e,delta,l,mid
def geometry(y,eps,known=None):
    z=carrier(y)
    r,v,d,e,delta,l,mid=variables(z,eps)
    c=2*np.cos(2*np.pi/P)
    h=y.reshape(len(y),-1)
    w=h[:,2:]+h[:,:-2]-c*h[:,1:-1]
    var=(w*w).mean(1)/(2+c*c)/P
    energy=(r*r).mean(1)
    speed=(delta*delta).mean(1)/eps
    sigma=var
    for it in range(3):
        rough=speed-(HEAT+2*sigma/eps)/energy
        clock=np.clip(.2*1.125**2+.8*1.5*rough,.15**2,3.**2)
        sigma=np.clip(var-2*eps*(2*HEAT+energy*clock)/(P*P*(2+c*c)),.01**2,.25**2)
    if known is not None:sigma=np.full_like(var,known**2)
    return dict(z=z,sigma=sigma,speed=clock,eps=eps)
def posterior_phase(obs,thermal=HEAT):
    """Local Gaussian approximation to the distribution of the latent clock difference."""
    z,eps,sig,nu=(obs[k] for k in ['z','eps','sigma','speed'])
    r,v,d,e,delta,l,mid=variables(z,eps)
    T=z.shape[1];id0=np.eye(T-1)
    L=2*id0-np.eye(T-1,k=1)-np.eye(T-1,k=-1)
    V=eps*nu[:,None,None]*id0+eps**2*1.3**2/3.
    D=thermal*eps/r[:,:-1]**2
    H=(tr(np.diff(np.eye(T),axis=1)[None]/r[...,None])@
          (np.diff(np.eye(T),axis=1)[None]/r[...,None]))
    Q=V+sig[:,None,None]*H+D[...,None]*id0
    R=np.linalg.solve(Q,V)
    C=V-V@R
    a=(tr(R)@delta[...,None])[...,0]
    b=np.tri(T,T-1,k=-1)
    cc=b@C@b.T
    u=np.diagonal(cc,axis1=-2,axis2=-1)
    var=u[:,:,None]+u[:,None,:]-2*cc
    amp=np.exp(1j*(a@b.T))
    return amp[:,:,None]*amp[:,None,:].conj()*np.exp(-.5*var)
def response(obs,mode='phase',damp=GAMMA):
    """G[b,t,s] is the effect of a complex source in period s on observation t."""
    z,eps=obs['z'],obs['eps'];t=z.shape[1]
    v=unit(z,.04)
    age=np.arange(t)[:,None]-np.arange(t)[None,:]
    cov=(eps*.5j*np.exp(-eps*damp*np.maximum(age,0))*((age>0)+.5*(age==0)))[None]
    if mode=='constant':return np.broadcast_to(cov,(len(z),t,t))
    if mode=='lag':
        ang=np.angle((z[:,1:]*z[:,:-1].conj()).sum(1))
        v=np.exp(1j*ang[:,None]*np.arange(t))
    if mode in ('ols','chirp','cubic'):
        base=np.vander(np.linspace(-1,1,t),{'ols':2,'chirp':3,'cubic':4}[mode])
        h=base@np.linalg.pinv(base)
        v=np.exp(1j*(np.unwrap(np.angle(z),axis=1)@h.T))
    if mode=='posterior':return cov*posterior_phase(obs)
    if mode=='shuffled':v=np.roll(v,1,axis=0)
    if mode=='prior':
        s=.5**2+.5*1.75+1.75**2
        return np.broadcast_to(cov*np.exp(-s*eps*abs(age)/6)*np.sinc(1.3*eps*age/np.pi),(len(z),t,t))
    if mode not in ('phase','lag','ols','chirp','cubic','shuffled'):raise ValueError(mode)
    return cov*v[:,:,None]*v[:,None,:].conj()
def features(z,eps,noise,nu,kind='weighted'):
    # Equivariant complex features. Coefficients are real and the readout has an extra -i.
    r,v,d,e,delta,l,m=variables(z,eps)
    a=e*l.real
    b=1j*e*l.imag
    if kind=='linear':return z
    basic=[z,v,a,b]
    if kind=='bare':return np.concatenate(basic,axis=1)
    s=noise[:,None]/eps
    rad=a/(HEAT+2*s)
    ang=b/(HEAT+2*s+nu[:,None]*m*m)
    fields=basic+[rad,ang]
    # Within-node temporal whitening at the amplitude and clock scales.
    T=z.shape[1]
    Q=np.eye(T-1)
    L=2*Q-np.eye(T-1,k=1)-np.eye(T-1,k=-1)
    R=(HEAT*Q+s[...,None]*L)
    A=R+nu[:,None,None]*m[...,None]**2*Q+(eps*1.3**2/3)*m[...,None]*m[:,None,:]
    h=np.linalg.solve(R,l.real[...,None])[...,0]*e
    k=np.linalg.solve(A,l.imag[...,None])[...,0]*e*1j
    fields.extend((h,k))
    if kind=='rich':
        fields.extend([h/(.3+m),k/(.3+m),h*nu[:,None],k*nu[:,None],e*(m-1)**2,
                  h*np.tanh(3*(m-1)),k*np.tanh(3*(m-1)),z*np.log(np.maximum(noise[:,None],1.e-8))])
    elif kind!='weighted':raise KeyError(kind)
    return np.concatenate(fields,axis=1)
def library(obs,kind='weighted',z=None):
    return features(obs['z'] if z is None else z,obs['eps'],obs['sigma'],obs['speed'],kind)
def sensitivity(obs,kind,mode,step=.0002):
    # The phase/scale approximation in G is frozen during the derivative.
    G=response(obs,mode) if isinstance(mode,str) else mode
    out=[]
    for j in range(G.shape[-1]):
        def diff(t):
            a=library(obs,kind,obs['z']+t)
            b=library(obs,kind,obs['z']-t)
            return ((a-b)/(2*step)).sum(0)
        v=G[:,:,j]*step
        out.append(diff(v).imag-diff(1j*v).real)
    return np.stack(out,axis=1)/len(G)
def baseline(obs):
    return obs['z'],np.zeros_like(obs['z'])
def moment(obs,kinds,modes,gold=None,step=.0002):
    out={}
    for kind in kinds:
        F=library(obs,kind)
        H=(F.conj().T@F).real/len(F)
        y={}
        for mode in modes:
            if mode=='gold':
                y[mode]=(1j*F.conj().T@gold).real/len(F)
            else:y[mode]=sensitivity(obs,kind,mode,step)
        out[kind]=H,y
    return out
def fit_normal(H,B,ridge):
    D=np.diag(H).clip(min=1.e-8)
    return np.linalg.solve(H+np.diag(ridge*D),B)
def fit(y,eps,mode='phase',kind='weighted',ridge=.03):
    obs=geometry(y,eps)
    H,Y=moment(obs,[kind],[mode])[kind]
    return dict(mode=mode,kind=kind,eps=eps,ridge=ridge,coef=fit_normal(H,Y[mode],ridge))
def predict_obs(obs,p):
    return obs['z'],-1j*(library(obs,str(p['kind']))@p['coef'])
def predict(y,p):
    return predict_obs(geometry(y,float(p['eps'])),p)
def eff(m,g,truth):
    f=column(m),column(g)
    c=even_dot(f,truth)
    v=even_dot(f,f)
    return dict(variance=v,cov=c,scale=c/v,J=c**2/v,signed=c*abs(c)/v)
def verify():
    x=phy.singletons(256,1400000000,.06,smoothed=True)
    obs=geometry(x['y'],.06)
    G=response(obs,'phase')
    # F=z gives 2 Im E(G) exactly.
    a=sensitivity(obs,'linear','phase')
    b=2*G.mean(0).imag
    v=posterior_phase(obs)
    r=dict(deriv=abs(a-b).max(),hermitian=abs(v-tr(v).conj()).max(),min_eigen=np.linalg.eigvalsh(v).min())
    k=fit(x['y'],.06,kind='bare')
    r['flip']=max(abs(x+y).max() for x,y in zip(predict(x['y'],k),predict(-x['y'],k)))
    print(r)
    assert max(abs(r[q])for q in ['deriv','hermitian','flip'])<1.e-8 and r['min_eigen']>-1.e-9
    record('transport_check',r)
def study():
    rows=[]
    kinds=['linear','bare','weighted','rich']
    modes=['constant','prior','lag','chirp','phase','posterior','gold']
    for j,eps in enumerate((.06,.12,.015)):
        seed=1400100000+100000*j
        d=phy.singletons(4096,seed,eps,smoothed=True)
        h=phy.singletons(8192,seed+5000,eps,smoothed=True)
        gold=nf.decompose(d,True)[1]
        truth=h['sm'],h['su']
        u=geometry(d['y'],eps);v=geometry(h['y'],eps)
        base=nf.estimate(h['y'],eps)
        rows.append(dict(eps=eps,kind='analytic',mode='base',ridge=0.,**eff(base['z'],base['u'],truth)))
        print('analytic',rows[-1],flush=True)
        for k in kinds:
            H,Y=moment(u,[k],modes,gold)[k]
            F=library(v,k)
            for m in modes:
                for ridge in (.003,.03,.15):
                    P=fit_normal(H,Y[m],ridge)
                    z=-1j*(F@P)
                    rows.append(dict(eps=eps,kind=k,mode=m,ridge=ridge,**eff(v['z'],z,truth)))
            print(k,eps,[round(float(t['signed']),4)for t in rows[-len(modes)*3:]],flush=True)
            save('transport_dev',rows)
if __name__=='__main__':verify();study()
