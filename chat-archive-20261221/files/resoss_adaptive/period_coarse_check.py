"""Single-thread checks for the compact resonance generator. Prints all results.
Run with python -B -W error period_coarse_check.py --blocks 32 --n 256.
The only files needed are period_core.py, common.py and period_coarse.py.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from time import perf_counter
from math import sqrt,pi,cos,sin,exp
import argparse
import hashlib
from pathlib import Path
import numpy as np
from numba import njit
import period_core as p
import period_coarse as c

TAU=.72
P,S=c.P,c.S
BASE=1470100000
KINDS=("fine","average","clock","thermal","endpoint","full")

def thin(data,m):
    q,p0,F,g,d,nu,sig,e,w,err=data
    z=np.empty((*w.shape[:3],P+4))
    z[...,:P]=(w[...,::2]+w[...,1::2])/np.sqrt(2.)
    for l,freq in enumerate([1,m]):
        z[:,:,l,P:P+2]=e[:,:,l]@c._heat_maps(freq,[0])[0][0].T
    z[...,P+2:]=err
    return q,p0,F,g,d,nu,sig,z

def avg_draws(n,K,m,seed):
    a,rng,share=c._header(n,K,m,seed,"mix")
    z=rng.standard_normal((n,K,2,P+4))
    z[share,:,1,:P]=z[share,:,0,:P]
    return (*a,z)

def basis(m):
    return np.ascontiguousarray(np.exp((2j*np.pi/P)*np.array([[1.],[float(m)]])*np.arange(P)))

@njit
def _average(q,p0,F,g,d,nu,sig,z,m,C,tau,theta):
    n,K=z.shape[:2];eps=tau/K
    Y=np.empty((n,K,2),dtype=np.complex128)
    L=np.empty((n,2));V=np.empty(n)
    x=np.empty(2,dtype=np.complex128);b=np.empty(2)
    for i in range(n):
        H=D=0.
        for j in range(2):
            x[j]=complex(q[i,j],-p0[i,j])/sqrt(2.)
            b[j]=sqrt(eps*F[i,j]*g[i,j])
        for k in range(K):
            u,v=x[0],x[1]
            for j in range(2):
                r=z[i,k,j]
                clock=0.
                y=0.j
                for l in range(P):
                    a=C[j,l]
                    y+=(a*complex(cos(clock),sin(clock))*x[j]).real*a.conjugate()
                    clock+=sqrt(eps/P)*nu[i,j]*r[l]
                Y[i,k,j]=y*(2./P)+sig[i,j]*complex(r[P+2],r[P+3])
                R=1j*2.**(-.5*(m+1))*(m*u.conjugate()**(m-1)*v if j==0 else u**m)
                s=eps*R/b[j]
                xi=complex(r[P],r[P+1])
                H+=(xi.conjugate()*s).real
                D+=(s.conjugate()*s).real
                x[j]=complex(cos(clock),sin(clock))*(
                  (1.+eps*complex(-g[i,j],d[i,j]))*x[j]+b[j]*xi+theta*eps*R)
        L[i,0]=H;L[i,1]=H*H-D;V[i]=D
    return Y,L,V

def average(data,m,tau=TAU,theta=0.):
    return _average(*data,m,basis(m),tau,float(theta))

@njit
def _micro(Q,P0,F,g,d,nu,sig,e,w,err,m,C,tau,theta):
    n,K=e.shape[:2]
    h=tau/K/S
    Y=np.empty((n,K,2),dtype=np.complex128)
    L=np.empty((n,2));V=np.empty(n)
    q=np.empty(2);p0=np.empty(2);b=np.empty(2);a=np.empty(2);omega=np.empty(2)
    for i in range(n):
        H=D=0.
        for j in range(2):
            q[j]=Q[i,j];p0[j]=P0[i,j]
            a[j]=exp(-2*g[i,j]*h)
            b[j]=sqrt(F[i,j]*(1.-a[j]*a[j]))
            omega[j]=2*pi*(m if j else 1.)/S+h*d[i,j]
        for k in range(K):
            for j in range(2):
                Y[i,k,j]=sig[i,j]*complex(err[i,k,j,0],err[i,k,j,1])
            for t in range(S):
                f1=m*q[0]**(m-1)*q[1]
                f2=q[0]**m
                for j in range(2):
                    if t%2==0:
                        Y[i,k,j]+=sqrt(2.)/P*q[j]*C[j,t//2].conjugate()
                    ang=omega[j]+sqrt(h)*nu[i,j]*w[i,k,j,t]
                    xi=e[i,k,j,t]
                    dv=-h*(.5 if t==0 and k==0 else 1.)*a[j]*(f2 if j else f1)/b[j]
                    H+=dv*xi
                    D+=dv*dv
                    v=a[j]*p0[j]+b[j]*(xi+theta*dv)
                    q[j],p0[j]=q[j]*cos(ang)+v*sin(ang),v*cos(ang)-q[j]*sin(ang)
        L[i,0]=H;L[i,1]=H*H-D;V[i]=D
    return Y,L,V

def micro(data,m,tau=TAU,theta=0.):
    return _micro(*data,m,basis(m),tau,float(theta))

def time_one(f):
    t=perf_counter()
    f()
    return perf_counter()-t

def verify(n=64,K=12):
    print("SHA256",hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest())
    print("cold seconds (m=2)",flush=True)
    data=p.draws(n,K,2,BASE)
    print("tables",time_one(lambda: c._tables(2)))
    print("compact",time_one(lambda: c.batch(n,K,2,BASE)))
    print("fast averaged",time_one(lambda: average(thin(data,2),2)))
    print("fast physical",time_one(lambda: micro(data,2)))
    print("physical reference",time_one(lambda: p.physical(data,2)))
    for m in (1,2,3):
        data=p.draws(n,K,m,BASE+m)
        x=thin(data,m)
        z=c.compress(data,m)
        for k,v in zip(z[:7],c.draws(n,K,m,BASE+m)[:7]):
            np.testing.assert_array_equal(k,v)
        y,l,d=micro(data,m)
        yy,ll,dd=p.physical(data,m)
        y1=micro(data,m,theta=-.08)[0]
        y2=p.physical(data,m,theta=-.08)[0]
        e0=max(np.max(abs(y-yy)),np.max(abs(l-ll[:,0,:])),np.max(abs(d-dd[:,0])),np.max(abs(y1-y2)))
        e1=max(np.max(abs(a-b)) for a,b in zip(average(x,m),p.averaged(data,m)))
        assert e0<2.e-9 and e1<2.e-9,(e0,e1)
        yy,ll,_=c.generate(z,m)
        np.testing.assert_allclose(yy,c.generate(z,m,theta=0.),atol=0.,rtol=0.)
        q,p0=data[:2]
        f0=q[:,0,None]*np.cos(c.PHASE)+p0[:,0,None]*np.sin(c.PHASE)
        f1=q[:,1,None]*np.cos(m*c.PHASE)+p0[:,1,None]*np.sin(m*c.PHASE)
        u,v=((q-1j*p0)/np.sqrt(2.)).T
        ze=0.
        for f,d0,R in ((1,m*f0**(m-1)*f1,m*np.conj(u)**(m-1)*v),(m,f0**m,u**m)):
            U,Q,M,L,_=c._heat_maps(f,[0.])
            np.testing.assert_allclose(U[0]@L[0].T,0.,atol=2.e-14)
            np.testing.assert_allclose(Q[0],np.eye(2),atol=2.e-14)
            coeff=-(d0@U[0].T)@np.array([1.,1j])/(2.*np.sqrt(S))
            ze=max(ze,np.max(np.abs(coeff-1j*2.**(-.5*(m+1))*R)))
        assert ze<1.e-12
        print("verify m micro avg response",m,e0,e1,ze,flush=True)

def speed(n=512,reps=5):
    print("end-to-end median microseconds per record: m K "
          "reference-path+7 reference-average path-only fast-average compact")
    for m in (1,2,3):
        for K in (12,24,48):
            times=[]
            for j in range(reps+1):
                seed=BASE+10000*m+100*K+j
                funcs=[lambda:p.physical(p.draws(n,K,m,seed),m),
                       lambda:p.averaged(p.draws(n,K,m,seed),m),
                       lambda:micro(p.draws(n,K,m,seed),m),
                       lambda:average(avg_draws(n,K,m,seed),m),
                       lambda:c.batch(n,K,m,seed)]
                row=np.empty(len(funcs))
                for v in np.random.default_rng(seed).permutation(len(funcs)):
                    row[v]=time_one(funcs[v])/n*1.e6
                if j:times.append(row)
            print(m,K,np.around(np.median(times,axis=0),3),flush=True)

def probes(y,m):
    n,K,_=y.shape
    low,high=y[:,:,0],y[:,:,1]
    vals=[]
    # Smooth features for the null law and signed-symmetric alternatives.
    for x in (low,high):
        a=abs(x)**2
        inc=abs(np.diff(x,axis=1))**2
        vals.extend([a.mean(1),(a**2).mean(1),abs(x.mean(1))**2,a[:,-1],
                     inc.mean(1), (inc**2).mean(1), np.exp(-12.*inc).mean(1),
                     abs(x[:,-1]-x[:,0])**2])
    r=low.conj()**m*high
    vals.extend([(r.real**2).mean(1),(r.imag**2).mean(1),abs(r.mean(1))**2,
                 abs(r[:,-1]-r[:,0])**2])
    # Odd in the high mode, so useful for a signed drive at zero.
    s=[r.imag.mean(1),r[:,-1].imag]
    for lag in (1,K//4,K-1):
        a=low[:,:-lag].conj()
        b=low[:,lag:].conj()
        c0=high[:,:-lag]
        c1=high[:,lag:]
        s.extend([(a**m*c1).imag.mean(1),(b**m*c0).imag.mean(1),
                  (b*a**(m-1)*c0).imag.mean(1)])
    return np.stack(vals,axis=1),np.stack(s,axis=1)

def evaluate(f,m,delta):
    y0=f(0.)
    p0,_=probes(y0,m)
    ap,bp=probes(f(delta),m)
    am,bm=probes(f(-delta),m)
    return y0,(p0,(bp-bm)/(.2e1*delta),(ap-2*p0+am)/(delta**2))

def funcs(data,m):
    z=c.compress(data,m)
    a=thin(data,m)
    if "frozen" in KINDS:
        import period_coarse_second as sec
        return [lambda theta:micro(data,m,theta=theta)[0],
                lambda theta:average(a,m,theta=theta)[0],
                lambda theta:c.generate(z,m,theta=theta),
                lambda theta:sec.generate(z,m,theta=theta,mode="resonant"),
                lambda theta:sec.generate(z,m,theta=theta,mode="frozen")]
    return [lambda theta:micro(data,m,theta=theta)[0],
            lambda theta:average(a,m,theta=theta)[0]]+[
            lambda theta,k=k:c.generate(z,m,theta=theta,variant=k) for k in KINDS[2:]]

def block(m,K,n,seed,clock,delta):
    data=p.draws(n,K,m,seed,clock=clock)
    f=funcs(data,m)
    ref,base=evaluate(f[0],m,delta)
    means=[[b.mean(0)] for b in base]
    var=[(b*b).mean(0) for b in base]
    l2=[]
    for fn in f[1:]:
        y,r=evaluate(fn,m,delta)
        l2.append((abs(y-ref)**2).mean())
        for j,t in enumerate(r):
            means[j].append(t.mean(0))
    return np.array(l2),tuple(map(np.stack,means)),tuple(var)

def report(rows,index):
    means=np.stack([r[1][index] for r in rows])
    squares=np.stack([r[2][index] for r in rows])
    B=len(rows)
    # Correct Monte Carlo noise in squared means via the cross-block product.
    # The finite-batch estimate of the common normalizer remains a plug-in.
    def estimate(w,m2):
        std2=m2.mean(0)-w[:,0].mean(0)**2
        assert std2.min()>0.
        f=w[:,0]
        def corrected(v):
            return v.mean(0)**2-v.var(0,ddof=1)/len(v)
        num=(corrected(w[:,1:]-w[:,:1])/std2).sum(-1)
        den=(corrected(f)/std2).sum() if index else len(std2)
        assert den>0.,den
        return num/den
    a=estimate(means,squares)
    loo=np.stack([estimate(np.delete(means,j,0),np.delete(squares,j,0)) for j in range(B)])
    # Standard errors for normalized squared errors, not for the square root.
    se=loo.std(0,ddof=0)*np.sqrt(B-1)
    return a,se

def bias(m,K,n,B,clock,delta):
    seed=BASE+100000*m+1000*K
    rows=[block(m,K,n,seed+b,clock,delta) for b in range(B)]
    rmse=np.sqrt(np.mean([r[0] for r in rows],axis=0))
    t=[report(rows,j) for j in range(3)]
    print("bias m K",m,K,"paired-RMSE",np.round(rmse,6))
    print("normalized squared error +- jackknife SE: null *10000, d1 *100, d2 *100")
    for i,k in enumerate(KINDS[1:]):
        print(k," ".join(f"{a[i]*v:.4f}({s[i]*v:.4f})" for (a,s),v in zip(t,[1.e4,100.,100.])))
    print(flush=True)

def stencil(n=128,delta=.003):
    for m in (1,2,3):
        data=p.draws(n,12,m,BASE+500000+m)
        a=np.zeros(2)
        for fn in funcs(data,m):
            _,x=evaluate(fn,m,delta)
            _,y=evaluate(fn,m,.5*delta)
            for j in (1,2):
                a[j-1]=max(a[j-1],np.linalg.norm(x[j]-y[j])/np.linalg.norm(y[j]))
        print("stencil m d1 d2",m,a,flush=True)

def main():
    global KINDS
    parser=argparse.ArgumentParser()
    parser.add_argument("--n",type=int,default=256)
    parser.add_argument("--blocks",type=int,default=32)
    parser.add_argument("--clock",choices=("mix","shared","independent"),default="mix")
    parser.add_argument("--delta",type=float,default=.003)
    parser.add_argument("--skip-speed",action="store_true")
    parser.add_argument("--speed-only",action="store_true")
    parser.add_argument("--second",action="store_true")
    parser.add_argument("--m",nargs="+",type=int,default=[1,2,3])
    parser.add_argument("--K",nargs="+",type=int,default=[12,24,48])
    a=parser.parse_args()
    if a.second:KINDS=("fine","average","full","resonant","frozen")
    if a.n<1 or a.blocks<3 or a.blocks>=1000 or a.delta<=0:raise ValueError("invalid controls")
    if min(a.K)<12 or max(a.K)>90:raise ValueError("K outside calibrated seed range")
    print(a)
    verify()
    if not a.skip_speed:speed()
    if a.speed_only:return
    stencil(delta=a.delta)
    for m in a.m:
        for K in a.K:bias(m,K,a.n,a.blocks,a.clock,a.delta)

if __name__=="__main__":
    main()
