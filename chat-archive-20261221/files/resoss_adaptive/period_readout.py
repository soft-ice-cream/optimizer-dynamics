"""Phase-aware feature extraction and odd/even heads for two measured modes."""
from common import *
from scipy.special import expit
from period_core import TAU
from functools import lru_cache
GAM=.1375
D=GAM*.465
SIG2=(.018**2+.018*.16+.16**2)/3.
CLOCK2=(.5**2+.5*1.75+1.75**2)/3.
def assemble(y,m,tau=TAU):
    if y.ndim!=3 or y.shape[2]!=2 or not np.iscomplexobj(y):
        raise ValueError('Expected two demodulated complex channels per period')
    n,T=y.shape[:2]
    if T<4 or not np.isfinite(y).all():raise ValueError('Need at least four finite samples.')
    eps=tau/T
    z=y.transpose(0,2,1)
    d=z[:,:,1:]*z[:,:,:-1].conj()
    da=np.angle(d)
    r=abs(z)
    v=z/np.maximum(1.e-8,r)
    rm=np.maximum(.2,.5*(r[:,:,1:]+r[:,:,:-1]))
    vm=v[:,:,:-1]*np.exp(.5j*da)
    b=vm[:,1]*vm[:,0].conj()**m
    c=2**(-.5*(m+1))
    amp1=c*m*rm[:,0]**(m-1)*rm[:,1]
    amp2=c*rm[:,0]**m
    fr=np.stack([-amp1*b.imag,amp2*b.imag],1)
    ft=np.stack([amp1*b.real,amp2*b.real],1)
    a=np.diff(r,axis=-1)+eps*(GAM*rm-.5*D/rm)
    # The measurement floor is estimated independently from each amplitude.
    hf=(np.diff(r,n=2,axis=-1)**2).mean(2)
    sig2=np.clip(.25*SIG2+.75*(hf-eps*D)/6,.018**2,.18**2)
    L=T-1;I=np.eye(L)
    N=np.eye(L,k=-1)+np.eye(L,k=1)
    W=(2./3.)*I+N/6
    Q=(eps*D)*W+sig2[:,:,None,None]*(2*I-N)
    rad=eps*fr
    tang=eps*ft
    def quad(obs,design,M):
        f=np.linalg.solve(M,design[...,None])[...,0]
        return (f*obs).sum(-1),(f*design).sum(-1)
    sr,hr=quad(a,rad,Q)
    def outer(x):
        return x[...,None]*x[...,None,:]
    basis=outer(rm)
    clock=(da*da).mean(-1)
    guess=(clock-((eps*D+2*sig2)/(rm*rm).mean(2)))/(np.array([[1.,m*m]])*eps)
    speed=np.clip(.4*CLOCK2+.6*1.5*guess.mean(1),.5**2,1.75**2)
    C=eps*speed[:,None,None]*W
    dv=eps**2*1.3**2/3.
    QQ=Q+np.array([1.,m*m])[None,:,None,None]*basis*C[:,None]
    QQ[:,1]+=dv*basis[:,1]
    st,ht=quad(rm*da,tang,QQ)
    # Competing clock model with one common Brownian rotation. Project onto the slow angle.
    rel=da[:,1]-m*da[:,0]
    psi=np.angle(b[:,1:]*b[:,:-1].conj())
    rel=np.angle(np.exp(1j*rel))
    U=Q[:,1]/basis[:,1]+m*m*Q[:,0]/basis[:,0]+dv
    nt=tang[:,1]/rm[:,1]-m*tang[:,0]/rm[:,0]
    sp,hp=quad(rel,nt,U)
    # Empirical correlation, regularized to avoid a hard clock decision.
    corr=(da[:,0]*da[:,1]).mean(1)/np.sqrt(np.maximum(1.e-9,clock[:,0]*clock[:,1]))
    pr=expit(11.*(corr-.38))
    first=sr.sum(1)+st.sum(1)
    second=sr.sum(1)+sp
    h1=hr.sum(1)+ht.sum(1)
    h2=hr.sum(1)+hp
    s=(1.-pr)*first+pr*second
    h=(1.-pr)*h1+pr*h2
    w=(1.-pr)*(first**2-h1)+pr*(second**2-h2)
    u=z[:,1]*z[:,0].conj()**m
    witness=(z[:,1,-1]*z[:,0,0].conj()**m).imag
    # Only measured features. Under high-channel sign reversal O changes sign, E is invariant.
    O=np.column_stack([sr,st,sp,first,second,s,witness,u[:,0].real,u[:,0].imag,
            u[:,-1].real,u[:,-1].imag,u.mean(1).real,u.mean(1).imag,
            (fr*a).sum(-1),(ft*rm*da).sum(-1),
            ft.mean(-1)])
    E=np.column_stack([hr,ht,hp,h1,h2,h,pr,corr,speed,sig2,clock,r[:,:,0],r[:,:,-1],r.mean(2),
                  r.std(2),np.mean(a*a,2),np.mean(rel*rel,1),w,s*s,sr**2,st**2,sp**2,
                  first**2-h1,second**2-h2,np.mean(psi**2,1)])
    return dict(odd=O,even=E,analytic=np.column_stack([s,w]),radial=np.column_stack([sr.sum(1),sr.sum(1)**2-hr.sum(1)]))
def features(y,m,tau=TAU,batch=512):
    d=[assemble(y[i:i+batch],m,tau) for i in range(0,len(y),batch)]
    return {k:np.concatenate([p[k]for p in d])for k in d[0]}
def norm(x):
    return dict(mean=x['even'].mean(0),sd=np.maximum(.001,x['even'].std(0)),width=np.sqrt((x['odd']**2).mean(0)+1.e-6))
def transform(x,config,clip=5.):
    a=np.clip((x['even']-config['mean'])/config['sd'],-clip,clip)
    b=np.clip(x['odd']/config['width'],-clip,clip)
    return b,a
def fixed_map(x,config,order,arch='ridge'):
    b,a=transform(x,config)
    if arch=='ridge':
        return b if order==1 else a
    if arch=='mix':
        h=np.tanh(a@config['weights']+config['biases'])
        if order==2:return np.column_stack([a,h])
        return np.column_stack([b,(b[:,:8,None]*h[:,None]).reshape(len(b),-1)])
    raise KeyError(arch)
def linear_context(x,order,arch='ridge',seed=1410123456,width=16,ridge=.03):
    config=norm(x);g=np.random.default_rng(seed)
    config.update(order=order,arch=arch,ridge=ridge)
    if arch=='mix':
        k=x['even'].shape[1]
        config.update(weights=g.normal(size=(k,width))/np.sqrt(k),biases=g.normal(size=width)*.4)
    F=fixed_map(x,config,order,arch)
    A=F.T@F/len(F)+ridge*np.eye(F.shape[1])
    return config,F,A
def model(x,labels,order,**opts):
    config,F,A=linear_context(x,order,**opts)
    config['output']=np.linalg.solve(A,F.T@labels/len(F))
    return config
def estimate(x,model):
    return fixed_map(x,model,int(model['order']),str(model['arch']))@model['output']
def neural(x,config):
    odd,even=transform(x,config)
    def run(a):
        h=np.column_stack([a,even])
        for k in range(3):
            h=h@config[f'w{k}'].T+config[f'b{k}']
            if k<2:h=h*expit(h)
        return h
    u,v=run(odd),run(-odd)
    return np.column_stack([u[:,0]-v[:,0],u[:,1]+v[:,1]])*.5*config['scale']
def verify():
    import period_core as pc
    allchecks=[]
    for m in (1,2,3):
        y=pc.batch(512,12,m,1411016000+m*100,theta=0.)
        x=features(y,m)
        y[:,:,1]*=-1
        z=features(y,m)
        err=dict(m=m,even=abs(x['even']-z['even']).max(),odd=abs(x['odd']+z['odd']).max(),
                 analytic=abs(x['analytic']-z['analytic']*np.array([-1.,1.])).max())
        print(err)
        assert max(list(err.values())[1:])<1.e-8
        allchecks.append(err)
    record('period_features_check',allchecks)
if __name__=='__main__':verify()
