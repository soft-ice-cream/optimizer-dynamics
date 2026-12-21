"""Isolated, six-mode stochastic kick/rotate system. No averaged simulator."""
import os, sys, csv, time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
from numba import njit
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
CACHE=ROOT/'cache'
CASES=('one','two','fastgap','off','null')
R=20
TAU=.6
def put(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8')as f:return list(csv.DictReader(f))
def params(case,S=32):
    if case not in CASES:raise KeyError(case)
    omega=np.array([1.,2.,1.31,1.52,1.77,2.35])
    if case=='two':omega[5]=2.
    if case=='off':omega[1]=2.18
    K=2 if case=='fastgap'else 16
    a=0. if case=='null'else .55
    h=TAU/(K*S)
    angle=2*np.pi/S*omega+h*np.array([0.,.4,-.15,.1,-.17,-.35])
    damp=np.exp(-2.*.12*h)
    return K*S,(np.cos(angle),np.sin(angle),a*h,damp,np.sqrt(.22*(1.-damp*damp)))
def start(n,rng):
    return np.sqrt(rng.uniform(.45,1.55,(n,6)))*np.exp(1j*rng.uniform(-np.pi,np.pi,(n,6)))
def energy(z):
    return np.abs(z)**2
def phase(z,j):
    return z[:,0].conj()**2*z[:,j]
@njit(inline='always')
def soft(x):
    t=abs(x)-4.
    if t<=0.:return x,1.
    a=1./(1.+t*t*t*t)
    p=np.sqrt(np.sqrt(a))
    return (1. if x>0. else -1.)*(4.+t*p),a*p
@njit
def step(z,noise,c,s,amp,g,b):
    # q=sqrt(2)*Re z, p=-sqrt(2)*Im z. Kick is minus the gradient of +a*f(q0)^2*sum f(qj).
    out=np.empty_like(z)
    q=np.zeros(6);p=q.copy();df=q.copy()
    peak=np.zeros(len(z))
    for i in range(len(z)):
        for j in range(6):
            q[j]=np.sqrt(2.)*z[i,j].real
            p[j]=-np.sqrt(2.)*z[i,j].imag
        for l in range(noise.shape[1]):
            x,dx=soft(q[0])
            v=0.
            for j in range(1,6):
                w,dw=soft(q[j]);v+=w
                df[j]=x*x*dw
            df[0]=2.*x*dx*v
            for j in range(6):
                peak[i]=max(peak[i],abs(q[j]))
                p1=g*(p[j]-amp*df[j])+b*noise[i,l,j]
                q[j],p[j]=c[j]*q[j]+s[j]*p1,c[j]*p1-s[j]*q[j]
        for j in range(6):out[i,j]=complex(q[j],-p[j])/np.sqrt(2.)
    return out,peak
def evolve(z,case,rng,S=32):
    # The penultimate axis contains distinct initial states coupled by the same future noise.
    n,m,_=z.shape
    count,p=params(case,S)
    y=np.empty_like(z); peak=np.zeros((n,m))
    for i in range(0,n,128):
        a=z[i:i+128]
        noise=rng.standard_normal((len(a),count,6))
        for k in range(m):
            y[i:i+128,k],peak[i:i+128,k]=step(np.ascontiguousarray(a[:,k]),noise,*p)
    assert np.isfinite(y).all()
    return y,peak
def seed(case,r,task=0):
    return 4710000000+100000000*task+1000000*CASES.index(case)+r*1000
def path(case,r):
    return CACHE/f'{case}_{r:02d}.npz'
def make(case,r):
    f=path(case,r)
    if f.exists():
        with np.load(f)as h:assert int(h['seed'])==seed(case,r) and h['z'].shape==(4,2048,6)
        return
    s=seed(case,r)
    g=np.random.default_rng(s)
    z=start(2048,g)[:,None,:]
    a=[z[:,0]];p=[]
    for k in range(4):
        z,u=evolve(z,case,g)
        p.append(u[:,0])
        if k!=2:a.append(z[:,0])
    perm=np.random.default_rng(s+1).permutation(6)
    np.savez(f,z=np.stack(a)[:,:,perm],perm=perm,peaks=np.stack(p),seed=s)
def check():
    rng=np.random.default_rng(75)
    z=start(24,rng)
    z[0,0]=3.6
    z[1,1]=-4.3
    for case in CASES:
        N,p=params(case)
        noise=rng.standard_normal((len(z),N,6))
        end,pk=step(z,noise,*p)
        y=z.copy()
        c,s,amp,g,b=p
        for e in noise.transpose(1,0,2):
            q=np.sqrt(2.)*y.real
            t=np.maximum(0.,abs(q)-4.)
            f=np.sign(q)*(np.minimum(abs(q),4.)+t/(1.+t**4)**.25)
            D=np.column_stack([2*f[:,0]*f[:,1:].sum(1),np.broadcast_to(f[:,:1]**2,(len(z),5))])/(1.+t**4)**1.25
            y=(c+1j*s)*(y.real+1j*(g*(y.imag+amp*D/np.sqrt(2.))-b*e/np.sqrt(2.)))
        assert abs(y-end).max()<1.e-9
        print(case,'independent complex error',abs(y-end).max())
    print('PASS')
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:
        CACHE.mkdir(exist_ok=True)
        w,n=map(int,sys.argv[1:])
        begin=time.perf_counter()
        for r in range(w,R,n):
            for k in CASES:make(k,r)
            print(r,round(time.perf_counter()-begin,2),flush=True)
