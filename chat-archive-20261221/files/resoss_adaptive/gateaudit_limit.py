"""Independent averaged ODE and finite-K clock bridge audit in the inner tube.

The limit uses explicit derivatives of the resonant complex monomials. Compare
it to both full and bridge-free physical moment kernels at identical clock
angles. No fitted model, external trajectory cache, or training data are used.
"""
from common import np, save
from gate_curve import Spec,base_state,micro
from scipy.integrate import solve_ivp
from dataclasses import replace

Z = np.array([.92+.14j,-.35+.71j])
GAIN = np.array([.12,-.09])
E0 = np.array([.92,.14,-.35,.71])
DIR = np.array([1.,1j,0.,0.])
DIR2 = np.array([0.,0.,1.,1j])
NAMES = ('E','V','B','T')


def drift_jets(y,d):
    m = d.m
    x,z = y[0]+1j*y[1],y[2]+1j*y[3]
    g,l = -d.gamma[0], -d.gamma[1]+1j*d.detune
    p,q = 1j*2.**(-.5*(m+1))*GAIN
    r = x.conjugate()
    u,v = DIR.conj(),DIR2
    a,b = g*x+p*m*r**(m-1)*z, l*z+q*x**m
    da = g*DIR+p*m*r**(m-1)*v
    db = l*v+q*m*x**(m-1)*DIR
    ha = np.zeros((4,4),complex)
    hb = np.zeros_like(ha)
    if m>=2:
        c = p*m*(m-1)*r**(m-2)
        da += c*z*u
        ha += c*(np.outer(u,v)+np.outer(v,u))
        hb += q*m*(m-1)*x**(m-2)*np.outer(DIR,DIR)
    if m>=3:
        ha += p*m*(m-1)*(m-2)*r**(m-3)*z*np.outer(u,u)
    return tuple(np.array([a.real,a.imag,b.real,b.imag])
                 for a,b in ((a,b),(da,db),(ha,hb)))


def unpack(y):
    return y[:4],y[4:20].reshape(4,4),y[20:24],y[24:].reshape(4,4,4)


def averaged(d):
    G = np.diag(np.repeat(np.asarray(d.gamma)*d.temperature*d.heat**2,2))
    def rhs(_,y):
        x,V,B,M = unpack(y)
        v,D,H = drift_jets(x,d)
        p = D@V+V@D.T+G
        b = D@B+.5*np.einsum('ijk,jk->i',H,V)
        t = (np.einsum('ij,jab->iab',D,M)+np.einsum('aj,ijb->iab',D,M)
             +np.einsum('bj,iaj->iab',D,M)+V.T@H@V)
        return np.r_[v,p.ravel(),b,t.ravel()]
    y0 = np.r_[E0,np.zeros(84)]
    ref = solve_ivp(rhs,[0.,d.tau],y0,method='DOP853',atol=1.e-14,rtol=1.e-11)
    assert ref.success
    h = d.tau/128
    y = y0
    for _ in range(128):
        f = rhs(0.,y)
        g = rhs(0.,y+h*f/2)
        p = rhs(0.,y+h*g/2)
        q = rhs(0.,y+h*p)
        y = y+(h/6.)*(f+2.*g+2.*p+q)
    error = np.max(abs(y-ref.y[:,-1]))
    assert error<1.e-10
    x,V,B,M = unpack(ref.y[:,-1])
    T = M+M.transpose(2,0,1)+M.transpose(1,2,0)
    return (x,V,B,T),error


def finite(d,phi):
    z,a = np.tile(Z,(len(phi),1)),np.tile(GAIN,(len(phi),1))
    x,V,B = base_state(z,a,d,phi)
    P,T = micro(z,a,d,phi)
    assert np.max(abs(V-P))<1.e-9
    return x,V,B,T


def maxnorm(a):
    return np.linalg.norm(a.reshape(len(a),-1),axis=1).max()


def main():
    out = []
    step = .025
    offsets = np.arange(-2,3)*step
    grid = np.r_[np.linspace(-2.4,2.4,17),np.concatenate([q+offsets for q in (-1.,0.,1.)])]
    def slope(a):
        u = a[17:].reshape(3,5,-1)
        return (u[:,0]-8.*u[:,1]+8.*u[:,3]-u[:,4])/(12.*step)
    for m in (1,2,3):
        d = Spec(m=m,tau=.72,nu=.5,heat=.9)
        target,ode = averaged(d)
        for K in (4,8,16,32,64,128,256,512):
            d = replace(d,K=K)
            full = finite(d,grid)
            thermal = finite(replace(d,nu=0.),grid)
            for name,F,H,P in zip(NAMES,full,thermal,target):
                out.append(dict(m=m,K=K,quantity=name,integrator=ode,
                    full=maxnorm(F-P),thermal=maxnorm(H-P),bridge=maxnorm(F-H),
                    derivative=maxnorm(slope(F)),bridge_derivative=maxnorm(slope(F-H))))
        print(m,'integrators',ode)
        for p,q in zip(out[-8:-4],out[-4:]):
            print(q['quantity'],'K=512',*[format(q[k],'.5g')for k in ('full','bridge')],
                  'ratios',*[format(p[k]/q[k],'.6g') if q[k]>0. else '-' for k in ('full','bridge','derivative')],flush=True)
    save('gateaudit_limit',out)


if __name__=='__main__':
    main()
