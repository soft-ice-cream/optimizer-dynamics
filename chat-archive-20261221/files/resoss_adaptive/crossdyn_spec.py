"""One-mode nonlinear restoring force / Rayleigh drag. Public constants and inputs."""
from common import *
from period_core import S,quadrature
from period_store import dump,load
from posterior_gate import coupling
AMP=1.
TAU=.96
K=16
SIGMA_DET=.6
LAW={'duffing':(1.,0.),'mixed':(1.,.28),'rayleigh':(0.,1.)}
# Coefficients of the exact finite-step displacement demodulator.
C=quadrature(1)[0].copy()

def gain(r2):
    """32-angle approximation of the scalar averaged drift coefficient A(r)."""
    x=np.asarray(r2)[...,None]
    v=np.cos(2.*np.pi*np.arange(S)/S)**2
    return (2.*x*(v**2)/(1.+.5*x*v)**1.5).mean(-1)

def draws(n,seed,k=K):
    g=np.random.default_rng(seed)
    r=np.sqrt(2.*g.uniform(.45,1.85,n))
    a=g.uniform(-np.pi,np.pi,n)
    return (r*np.cos(a),-r*np.sin(a),g.uniform(.20,.70,n),g.uniform(.06,.18,n),
            g.normal(size=n),g.uniform(.22,.85,n),g.uniform(.015,.135,n),
            g.normal(size=(n,k,S)),g.normal(size=(n,k,S)),g.normal(size=(n,k,2)))

def proxies(data,law,tau=TAU,sd=SIGMA_DET):
    q,p,F,gamma,_,nu=data[:6]
    r2=F+(.5*(q*q+p*p)-F)*np.exp(-gamma*tau)
    denum=F*gamma
    base=tau*r2*gain(r2)**2
    a,b=LAW[law]
    return dict(energy=base*(a*a/(denum+(nu**2+sd**2*tau)*r2)+b*b/denum),
                dynamic_energy=base*(a*a/(denum+nu**2*r2)+b*b/denum),
                thermal=base*(a*a+b*b)/denum)
