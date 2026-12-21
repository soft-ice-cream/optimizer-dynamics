"""Independent forward models: a planar elastic pendulum and two modes with a quartic spring.
Time is measured in periods of the lower mode. These are simulations, not lab data.
"""
from common import *
from systems import params,noise
from exchange import CLOCK

def pend_force(x,y,L):
    # Residual gradient in canonical coordinates x, y=sqrt(2)*(vertical-L).
    u=y/np.sqrt(2.)
    r=np.sqrt(x*x+(u+L)**2)
    return 3.*x*(1.-L/r),3.*L*x*x/(np.sqrt(2.)*r*(r+u+L))
def pend_energy(x,y,L):
    u=y/np.sqrt(2.)
    r=np.sqrt(x*x+(L+u)**2)
    # remove constant and cancel nearly equal linear terms analytically
    return 2*(r-L)**2+L*x*x/(r+L+u)
def quart_force(x,y,k,sign):
    f=k*(x+sign*y)**3
    return f,f*sign
def generate(p,seed,eps=.06,case='pendulum',steps=64,frames=12,couple=True,ratio=.006,refine=1,noforce=False,even_only=False):
    m=2 if case=='pendulum' else 3
    assert case in ('pendulum','quartic') and refine in (1,2,4)
    L=1./ratio
    q=p['q'].copy();u=p['p'].copy();n=len(q)
    k=abs(p['kappa']);sign=np.sign(p['kappa'])
    ang=(2*np.pi/steps)*np.array([1.,m])
    co=np.cos(ang);si=np.sin(ang)
    decay=np.exp(-2*eps*p['gamma']/steps)
    amp=np.sqrt(-np.expm1(-4*eps*p['gamma']/steps)*p['force'])
    if noforce:decay=np.ones_like(decay);amp.fill(0)
    sub=decay**(1/refine)
    wt=sub[None]**np.arange(refine-1,-1,-1)[:,None,None]
    wt/=np.sqrt((wt*wt).sum(0))
    g=np.random.default_rng(seed)
    half_step=(np.pi if case=='pendulum' else .5*eps)/steps
    def apply():
        x,y=q.T
        if even_only:
            assert case=='quartic'
            f,h=k*x*(x*x+3*y*y),k*y*(y*y+3*x*x)
        else:
            f,h=pend_force(x,y,L) if case=='pendulum' else quart_force(x,y,k,sign)
        u[:,0]-=half_step*f
        u[:,1]-=half_step*h
    z=[(q-1j*u)/np.sqrt(2.)]
    peak=0.
    for j in range(frames-1):
        for a in range(steps):
            if couple:apply()
            e=g.normal(size=(n,2)) if refine==1 else (wt*g.normal(size=(refine,n,2))).sum(0)
            u=u*decay+amp*e
            q,u=q*co+u*si,u*co-q*si
            if couple:apply()
        z.append((q-1j*u)/np.sqrt(2.))
        peak=max(peak,float(np.max((abs(z[-1])**2).sum(1))))
    assert peak<200 and np.isfinite(z).all(),peak
    return np.stack(z,axis=1)
def setup_case(n,seed,stress=False):
    p=params(n,seed,stress,sector=3)
    return p
def draw(n,seed,case,eps=.06,steps=64,couple=True,ratio=.006,stress=False):
    p=setup_case(n,seed,stress)
    z=generate(p,seed+1,eps,case,steps,couple=couple,ratio=ratio)
    return abs(z+noise(p,seed+2,12))**2
def confound(R,seed,kind,sd=.35):
    # Test-only negative controls applied to an uncoupled measurement.
    if kind=='none':return R
    g=np.random.default_rng(seed)
    if kind=='common_level':
        a=g.choice([-1.,1.],len(R))[:,None,None]*sd
    elif kind in ('common','opposed'):
        a=g.choice([-1.,1.],len(R))[:,None,None]*sd*CLOCK[None,:,None]/11
        if kind=='opposed':a=a*np.array([1.,-1.])
    else:raise ValueError(kind)
    return R*np.exp(a)
def check():
    g=np.random.default_rng(67000001)
    x,y=g.normal(size=(2,512))
    L=1/.006
    h=1.e-4
    a,b=pend_force(x,y,L)
    f=(pend_energy(x+h,y,L)-pend_energy(x-h,y,L))/(2*h)-x
    j=(pend_energy(x,y+h,L)-pend_energy(x,y-h,L))/(2*h)-2*y
    e=max(abs(a-f).max(),abs(b-j).max())
    assert e<1.e-7,e
    p=setup_case(512,67000100)
    errs=[]
    for case in ('pendulum','quartic'):
        t=[generate(p,67000101,.06,case,sub,refine=128//sub) for sub in (32,64,128)]
        d=[np.mean(abs(v-t[-1])**2)**.5 for v in t[:-1]]
        q=[generate(p,67000101,.06,case,sub,noforce=True) for sub in (32,64,128)]
        drift=[]
        for z in q:
            x,y=(np.sqrt(2.)*z.real).transpose(2,0,1)
            a,b=(-np.sqrt(2.)*z.imag).transpose(2,0,1)
            if case=='pendulum':
                E=.5*a*a+b*b+pend_energy(x,y,L)
            else:
                K=p['kappa'][:,None]
                E=.5*(a*a+x*x+3*(b*b+y*y))+.06/(2*np.pi)*abs(K)*(x+np.sign(K)*y)**4/4
            drift.append(abs(E-E[:,[0]]).max())
        assert d[1]<d[0] and d[1]<.035,d
        assert drift[2]<drift[1]<drift[0]
        errs.append(dict(case=case,n=len(p['q']),rms32=d[0],rms64=d[1],drift32=drift[0],drift64=drift[1],drift128=drift[2]))
    print(e,errs)
    save('physical_refinement',errs)
    record('physical_force_check',dict(max_error=e))
if __name__=='__main__':check()
