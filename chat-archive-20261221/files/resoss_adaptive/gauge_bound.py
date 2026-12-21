"""A directional proof for the cost of imposing individual phase equivariance.
Direct 32-step deterministic split and independent transition-matrix checks."""
from common import *
from scipy.special import ive
from scipy.integrate import quad
from bridge import F
def atten(k,r,s):
    return quad(lambda v:v*ive(k,v*r/s**2)*np.exp(-.5*((v-r)/s)**2)/s**2,0,4,epsabs=1.e-13)[0]
def coefficient(r1,r2,s):
    M=24
    t,q=np.meshgrid(np.arange(M)*2*np.pi/M,np.arange(M)*2*np.pi/M,indexing='ij')
    a=r1*np.exp(1j*t.ravel());b=r2*np.exp(1j*q.ravel())
    z=np.column_stack([a,b])
    p=levels.expose(levels.setup(len(a),247000000),z)
    for k in ('force','gamma','clock','delta'):p[k][:]=0.
    p['sigma'][:]=s
    Y0=atten(1,r2,s)
    A=atten(4,r1,s)
    u=r2*r2/(4*s*s)
    D=np.sqrt(np.pi/8)/s*(ive(0,u)-ive(1,u))
    assert abs((atten(1,r2+1.e-5,s)-atten(1,r2-1.e-5,s))/2.e-5-D)<1.e-8
    v=np.zeros(12,complex);v[1]=-.04-.015j;v[11]=-v[1]
    S=v@np.arange(12)
    h=np.array([12,13,15,19])
    truth=-r1**4*A*S.conj()/(32*s**2)*(h*(D+Y0/r2)-66*r2*Y0/s**2)
    rows=[]
    for tau in (1.e-3,2.5e-4,6.25e-5,1.5625e-5,3.90625e-6):
        value=0.
        for sign in (-1.,1.):
            p['kappa'][:]=tau*sign
            path=levels.gen.simulate(p,247000001,eps=1.,steps=32,frames=20)
            y=F(path[:,h],p['sigma'][:,None,:])[:,:,1]
            hist=path[:,:12,1]
            offset=(r2*r2-abs(hist)**2).sum(1)/(2*s*s)
            vdot=((hist-b[:,None]).conj()*v).sum(1).real/s**2
            value+=.5*np.mean((A*np.exp(-4j*t.ravel()+offset)*np.sinh(vdot))[:,None]*y,axis=0)
        for tf,e,j in zip(h,value/(tau*tau),truth):
            rows.append(dict(r1=r1,r2=r2,sigma=s,tau=tau,h=tf-11,real=e.real,imag=e.imag,expected_re=j.real,
                        expected_im=j.imag,relative=abs((e-j)/j)))
    return rows
def transition(m,gamma=.14,bath=.55):
    s=32
    paths=256
    g=np.random.default_rng(247100000)
    u=g.normal(size=(s,paths))*m/np.sqrt(s)
    rows=[]
    for eps in (.02,.01,.005,.0025,.00125,.000625,.0003125):
        both=[]
        for sign in (-1,1):
            det=eps*.71 if m==2 else 0.
            phi=2*np.pi*m/s+det/s+sign*np.sqrt(eps)*u
            d=np.exp(-2*gamma*eps/s)
            mu=np.broadcast_to(np.array([.75,.84]),(paths,2)).copy()
            C=np.zeros((paths,2,2))
            for t in range(s):
                a,b=np.cos(phi[t]),np.sin(phi[t])
                rot=np.stack([a,-b,b,a],1).reshape(-1,2,2)
                mu[:,1]*=d
                mu=(rot@mu[:,:,None])[...,0]
                C[:,1,:]*=d;C[:,:,1]*=d
                C[:,1,1]+=bath*(1-d*d)/2
                C=rot@C@rot.swapaxes(1,2)
            ang=det+sign*np.sqrt(eps)*u.sum(0)
            p=(.75+.84j)*np.exp(-eps*gamma+1j*ang)
            m0=np.column_stack([p.real,p.imag])
            C0=.5*bath*(1-np.exp(-2*gamma*eps))*np.eye(2)
            both.append(np.column_stack([mu-m0,(C-C0).reshape(-1,4)]))
        r=np.sqrt((both[0]**2).mean())
        paired=np.sqrt(((.5*both[0]+.5*both[1])**2).mean())
        rows.append(dict(mode=m,eps=eps,conditional=r,clock_even=paired))
    for k,goal in [('conditional',1.5),('clock_even',2.)]:
        p=np.polyfit(np.log([q['eps'] for q in rows[-4:]]),np.log([q[k] for q in rows[-4:]]),1)[0]
        print(m,k,p)
        assert abs(p-goal)<.03
        for q in rows:q[k+'_power']=p
    return rows
def run():
    a=coefficient(1.12,.93,.15)+coefficient(.82,1.18,.11)
    b=transition(1)+transition(2)
    save('gauge_coefficient',a);save('gauge_null',b)
    e=max(v['relative'] for v in a if v['tau']==3.90625e-6)
    print(e)
    assert e<5.e-5
if __name__=='__main__':run()
