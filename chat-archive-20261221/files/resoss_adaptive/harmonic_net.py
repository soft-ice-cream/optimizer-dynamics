"""Second angular harmonic tests learned from null trajectories, with no rotation augmentation required."""
from harmonic_score import *
import action_score as sc
from exchange import B,TRAP,SLOPE,CLOCK
def path_features(x,m=2,kind='both'):
    h=harmonic(x,m)
    mean=h@TRAP
    center=np.where(abs(mean)>1.e-8,unit(mean),h[:,0])
    h0=center**2
    coord=h*center.conj()[:,None]
    u=unit(x)
    v=abs(x)
    phase=u[:,1:]*u[:,:-1].conj()
    phi=np.angle(phase)
    rphi=np.angle(phase[:,:,1]*phase[:,:,0].conj()**m)
    amps=(v**2).mean(1)
    slopes=np.einsum('ntj,t->nj',v*v,SLOPE)
    sm=slopes[:,0]-slopes[:,1]
    sd=np.einsum('ntj,t->nj',phi,B)
    psi=rphi@B
    hat=coord.imag@SLOPE
    cols=[abs(mean),coord.real,coord.imag,phi.reshape(len(x),-1),rphi,sd,
          (phi*phi).mean(1),np.log(.0001+(rphi*rphi).mean(1)),psi,hat,sd**2,
          sd[:,0]*sd[:,1],sd[:,0]*psi,psi**2,hat**2,psi*hat,
          (coord.imag**2).mean(1),coord.imag@CLOCK**2/143]
    if kind=='both':
        rough=(np.diff(v,axis=1)**2).mean(1)+.0002
        cols+=[v.reshape(len(x),-1),amps,slopes,sm,slopes*slopes,slopes[:,0]*slopes[:,1],
            np.log(rough),np.log(.002+v.var(1)),slopes/np.sqrt(rough),
            slopes*amps,slopes*psi[:,None],sm*psi,sm*hat,sd*sm[:,None],
            sd*slopes,sm**2,sm**2*amps[:,0],sm**2/(.005+rough.sum(1))]
    elif kind!='phase':raise KeyError(kind)
    return h0,np.column_stack(cols)
def pack(h,target):
    if target is None:v=h.conj()
    else:v=target*h.conj()
    return np.column_stack([v.real,v.imag])
def train(x,t,seed,m=2,kind='both',h=48,steps=1600,batch=512,lr=.003):
    anchor,a=path_features(x,m,kind)
    b=pack(anchor,t)
    mx,sx,my,sy=a.mean(0),a.std(0)+1.e-9,b.mean(0),b.std(0)+1.e-9
    a=(a-mx)/sx;b=(b-my)/sy
    g=np.random.default_rng(seed)
    w=sc.init(a.shape[1],h,b.shape[1],g)
    r=[np.zeros_like(p) for p in w];v=[p.copy() for p in r]
    for j in range(steps):
        ix=g.integers(0,len(a),size=batch)
        gs=sc.backward(a[ix],b[ix],w)
        step=lr*(.02+.49*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q
            r[i]=.999*r[i]+.001*q*q
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(r[i]/(1-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(p).all() for p in w)
    return dict(w=w,mx=mx,sx=sx,my=my,sy=sy,kind=kind,m=m)
def predict(x,model):
    anchor,a=path_features(x,model['m'],model['kind'])
    b=sc.forward((a-model['mx'])/model['sx'],model['w'])[0]*model['sy']+model['my']
    return anchor*(b[:,0]+1j*b[:,1])
def handcrafted(x,m=2):
    h=harmonic(x,m)
    mean=h@TRAP
    power=mean**2
    weights=abs(x)**2
    sx,sy=(np.einsum('ntj,t->nj',weights,SLOPE)).T
    psi=np.angle(h[:,1:]*h[:,:-1].conj())@B
    d=unit(x[:,1:])*unit(x[:,:-1]).conj()
    v1,v2=np.einsum('ntj,t->nj',np.angle(d),B).T
    # Physical phase velocities and amplitude increments in the small-noise limit.
    a,b=np.sqrt(weights.mean(1)).T
    ar1=m*a**(m-1)*b
    ar2=a**m
    real=ar1*a*v1+ar2*b*v2
    imag=ar1*sx/(2*a)-ar2*sy/(2*b)
    pooled=mean*(real+1j*imag)
    y=x[:,:,0].conj()**m*x[:,:,1]
    return dict(phase_lock=mean,phase_lock2=power,poly=y.mean(1)**2,
        impulse=pooled**2,relative=power*psi**2,swap=-power*(sx-sy)**2,
        cross=power*sx*sy,diff=power*(v2-m*v1)**2,
        exchange=power*(psi+1j*(sx-sy))**2,
        sy=-power*sy**2,step=-(np.diff(weights,axis=1)[:,:,0]*.5-np.diff(weights,axis=1)[:,:,1])**2@B*power)
def check():
    x,u,v=make(2048,101500000)
    rng=np.random.default_rng(101510000)
    a=rng.normal(size=(len(x),1,2))
    rot=np.exp(1j*a)
    gain=np.exp(.4*rng.normal(size=x.shape))
    errors=[]
    for m in (2,3):
        for k in ('both','phase'):
            model=train(x,v,101520000,m,k,steps=3)
            y=predict(x,model)
            z=predict(x*rot,model)
            g=rot[:,0,1]**2*rot[:,0,0].conj()**(2*m)
            errors.append(abs(z-g*y).max()/(1+abs(y).max()))
            if k=='phase':errors.append(abs(y-predict(x*gain,model)).max()/(1+abs(y).max()))
        f=handcrafted(x,m);s=handcrafted(x*rot,m)
        for k in f:
            p=rot[:,0,1]*rot[:,0,0].conj()**m if k=='phase_lock' else g
            errors.append(abs(s[k]-p*f[k]).max()/(1+abs(f[k]).max()))
    print(max(errors))
    assert max(errors)<1.e-9
    record('harmonic_net_check',dict(tests=len(errors),max_error=max(errors)))
if __name__=='__main__':check()
