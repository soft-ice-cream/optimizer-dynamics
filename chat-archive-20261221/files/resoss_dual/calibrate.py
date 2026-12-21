"""Fixed-sequence test on independent simulation records, frozen policies only."""
from data import *
from scipy.stats import binom,norm
from hashlib import sha256
from math import log,ceil
ALPHA=.0125
K=4.2
VAR=1+(.12*1.9)**2
D=.5
F=.4
T=.02
BUDGET=.01*(.10-T)
h=K/np.sqrt(VAR)
R=D/K*2*VAR*(h*norm.pdf(h)+(1-h*h)*norm.sf(h))
def step(g,v):
    a,b=v[:,:2].T
    active=a>0
    n=int(active.sum())
    x=g*(g*a[active]-2*b[active])
    mistakes=int(np.sum(x>0))
    p=float(binom.cdf(mistakes,n,.05)) if n else 1.
    rem=g*R
    L=max(0.,g*(F+2*D*K)-T)
    M=max(BUDGET,L+rem)
    W=np.clip(x-T,0.,L)+rem-BUDGET
    e=float(np.log1p(-.95*W/M).sum()+(len(v)-n)*np.log1p(-.95*rem/M))
    return dict(gamma=g,n=n,errors=mistakes,p=p,log_e=e,pass_freq=p<=ALPHA,
                pass_tail=e>=log(1/ALPHA),accepted=p<=ALPHA and e>=log(1/ALPHA))
