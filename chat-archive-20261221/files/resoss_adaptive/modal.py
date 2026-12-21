"""Training on frequency-specific resonant normal forms. Mechanics evaluated by separate real solvers."""
from orientation import *
import harmonic_net as hn
import transfer_physics as tp
from systems import init
from normal_form import torus
PENDCOEF=3*np.pi/np.sqrt(2.)
def force(a,b,m,k):
    c=1j*k*2.**(-.5*(m+1))
    return m*c*a.conj()**(m-1)*b,c*a**m
def normal(p,x,eps,k,m,diag=True):
    """Strang for damping and secular phase, explicit midpoint for exchange."""
    A=np.exp(-.5*p['gamma']*eps)
    def center(a,b):
        if m!=3 or not diag:return a,b
        I=abs(a)**2;J=abs(b)**2
        t=.375j*abs(k)
        return a*np.exp(t*(I+2*J)),b*np.exp(t*(J+2*I))
    a,b=center(*(x*A).T)
    f,g=force(a,b,m,k)
    u,v=force(a+.5*f,b+.5*g,m,k)
    return np.column_stack(center(a+u,b+v))*A
def group(n,seed,case,eps,lam,count=1,fixed=False,diag=True):
    m=2 if case=='pendulum' else 3
    assert case in ('pendulum','quartic')
    p=tp.setup_case(n,seed)
    x=init(p)
    obs=noise(p,seed+2,12)
    w,_=low_independent(p,seed+1,eps)
    k=eps*p['kappa'] if m==3 else PENDCOEF*.006*(1. if fixed else np.sign(p['kappa']))
    k=np.broadcast_to(k*lam,(n,))
    rows=[]
    for i in range(count):
        r=np.array([1.,np.exp(2j*np.pi*i/count)])
        z=[x*r]
        for v in w:z.append(normal(p,z[-1],eps,k,m,diag)+v*r)
        rows.append(np.stack(z,1)+obs*r)
        assert np.max(abs(rows[-1]))<10.
    return np.stack(rows,axis=1)
def measured(n,seed,case,eps,lam,sign=False,steps=64,even_only=False):
    assert n%512==0
    rows=[]
    for j in range(n//512):
        s=seed+100*j
        p=tp.setup_case(512,s)
        p['kappa']*=lam
        z=tp.generate(p,s+1,eps,case,steps,couple=lam!=0,ratio=.006*(lam if lam else 1.),even_only=even_only)
        x=z+noise(p,s+2,12)
        if sign:
            x[:,:,1]*=np.random.default_rng(s+9).choice([-1.,1.],512)[:,None]
        rows.append(x)
    return np.concatenate(rows)
def rep(x,m,degree=2):
    h,f=representation(x,m,'slim')
    if degree==1:
        a=soft(x,.085)
        h=soft((a[:,:,1]*a[:,:,0].conj()**m)@TRAP,.18)
    return h,f
def encode_x(x,m,degree=2):
    h,f=rep(flatten(x),m,degree)
    return h.reshape(x.shape[:2]),f.reshape(*x.shape[:2],-1)
def flatten(x):return x.reshape(-1,12,2)
def scale_x(x,m):
    f=rep(flatten(x),m)[1]
    return f.mean(0),f.std(0)+1.e-8
def hand(x,m):
    d=hn.handcrafted(x,m)
    h=hs.harmonic(x,m)
    x1,x2=(abs(x)**2).transpose(2,0,1)
    a,b=np.sqrt(x1.mean(1)),np.sqrt(x2.mean(1))
    v1,v2=np.einsum('ntj,t->nj',np.angle(x[:,1:]*x[:,:-1].conj()),B).T
    real=m*a**m*b*v1+a**m*b*v2
    imag=.5*m*a**(m-2)*b*(x1@SLOPE)-.5*a**m*(x2@SLOPE)/b
    ell1=(h@TRAP)*(real+1j*imag)
    return dict(hand1=ell1,hand2=d['impulse'],swap2=d['cross'],phase1=d['phase_lock'],phase2=d['phase_lock2'])
def learn(seed,case,eps,lam,n=3840,extended=False):
    fixed=case=='pendulum'
    m=2 if fixed else 3
    deg=1 if fixed else 2
    null=group(4096,seed+50,case,eps,0.)
    norm=scale_x(null,m)
    mu2=scale_x(null,2 if m==3 else 3)
    models={}
    def add(x,name,count,charge=deg,mm=m,other=False):
        scale=mu2 if other else norm
        hf=encode_x(x,mm,charge)
        law='raw' if count==1 else 'orbit'+str(count)
        w=fit(hf,scale,law,.3,seed+9000,steps=60,rows=480)
        models[name]=(mm,charge,scale,w)
        if count in (1,5) and not other:
            r=ridge(hf,scale,law,reg=.1)
            models[name+'_ridge']=(mm,charge,scale,r)
    for count in (1,3,4,5):
        x=group(n//count,seed+400,case,eps,lam,count,fixed)
        if count==3 and m==3:
            if extended:add(x,'cyc3',3)
        else:add(x,'raw' if count==1 else 'cyc'+str(count),count)
        if count in (1,5):
            if m==2:
                # Distinct sign-balanced population, random sensor orientation at train and test.
                label='sign_raw' if count==1 else 'sign5'
                y=group(n//count,seed+400,case,eps,lam,count,False)
                add(y,label,count,2)
                if count==5:add(y,'wrong_sign',count,2,3,True)
            if count==5:
                add(x,'wrong',count,deg,5-m,True)
                add(x,'other_charge',count,3-deg)
                if m==3:add(group(n//count,seed+400,case,eps,lam,count,False,False),'omit',count)
        if count==3 and m==2:
            add(x,'wrong3',count,deg,3,True)
    return models
def predict(x,models,case):
    out=hand(x,2 if case=='pendulum' else 3)
    modes={k:int(k[-1]) for k in out}
    cache={}
    for key,(m,deg,norm,w) in models.items():
        if (m,deg) not in cache:cache[m,deg]=rep(x,m,deg)
        out[key]=forward(cache[m,deg],w,norm)
        modes[key]=deg
    return out,modes
def coefficient():
    # Independently average the full real-coordinate impulse in a co-rotating frame.
    z=torus(11)
    p=tp.setup_case(len(z),380000000)
    p['gamma'][:]=0.
    err={}
    for case in ('pendulum','quartic'):
        m=2 if case=='pendulum' else 3
        for sign in (-1.,1.):
            drift=np.zeros_like(z)
            for t in range(64):
                r=np.exp(2j*np.pi*t/64*np.array([1.,m]))
                x,y=(np.sqrt(2.)*(z*r).real).T
                if m==2:
                    f,g=2*x*y*sign,x*x*sign
                else:f,g=tp.quart_force(x,y,np.ones(len(z)),sign)
                drift+=1j*np.column_stack([f,g])*r.conj()/(np.sqrt(2.)*64)
            def D(t):
                return (normal(p,z,.06,sign*t,m)-z)/t
            d=2*D(2.e-5)-D(4.e-5)
            err[f'{case}_{int(sign)}']=abs(d-drift).max()
    x,y=z.real.T
    def check(t):
        f,g=tp.pend_force(x,y,1./t)
        return 2*np.pi*np.column_stack([f,g])/t
    exact=PENDCOEF*np.column_stack([2*x*y,x*x])
    err['pend_leading']=abs(2*check(1.e-5)-check(2.e-5)-exact).max()
    assert max(err.values())<5.e-7,err
    for m in (2,3):
        x=group(64,380000200,'pendulum' if m==2 else 'quartic',.06,0.,5)
        for deg in (1,2):
            h,f=encode_x(x,m,deg)
            e=max(abs(f-f[:,[0]]).max(),abs(h-h[:,[0]]*np.exp(2j*deg*np.pi*np.arange(5)/5)).max())
            assert e<1.e-10
            err[f'rotation_{m}_{deg}']=e
    record('modal_check',err);print(err)
if __name__=='__main__':coefficient()
