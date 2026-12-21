"""Contract the clock covariance for a single design.

Exact finite sums via a Markov prefix and zero-padded FFT convolution.
No truncation in the Brownian bridge expansion. N is K times 32.
The reference phaseop.phase_cov is not called by the fast routine.
"""
from common import np,time,save
from period_core import S,njit
from scipy.fft import fft,next_fast_len
from phaseop import (vectorize,coefficients,clock_std,conditions,Spec,
                     prepare,phase_cov,heat_cov,frame,fast_curve)
from phaseop_data import noiseless
from math import exp


def coefficients_at_kicks(D,d):
    n=d.K*S
    m=d.m
    if D.shape!=(4,2*m*d.K):raise ValueError('Use one fixed design')
    A=D.reshape(4,d.K,2*m)
    a=.5*(A[:,:,:m]-1j*A[:,:,m:])
    idx=np.arange(n)
    k=np.arange(1,m+1)
    carrier=np.exp((4j*np.pi/S)*(idx[:,None]%S)*k)
    a=a[:,idx//S,:]*carrier
    return np.ascontiguousarray(np.concatenate([a,a.conj()],axis=2).transpose(1,2,0)),np.r_[k,-k]


@njit
def raw(A,k,s):
    n,l,p=A.shape
    step=-2.*s*s/n
    G=np.zeros((p,p))
    running=np.zeros((l,p),np.complex128)
    for j in range(n):
        for r in range(l):
            decay=exp(step*k[r]*k[r])
            for a in range(p):
                x=0.+0.j
                for q in range(l):
                    h=k[r]+k[q]
                    x+=A[j,q,a]*exp(step*j*h*h)
                z=running[r,a]+.5*x
                for b in range(p):
                    G[a,b]+=(z*A[j,r,b]).real
                running[r,a]=decay*(running[r,a]+x)
    return G+G.T


def aggregate(A,k,s):
    n=A.shape[0]
    R=int(k.max())*(n-1)
    idx=np.arange(n)[:,None]
    r=R+idx*k
    p=idx/n
    T=A*np.exp(-2.*s*s*k*k*p*(1.-p))[:,:,None]
    v=np.zeros((2*R+1,4),complex)
    np.add.at(v,r.ravel(),T.reshape(-1,4))
    return v.T


def mean_product(v,s,n):
    R=v.shape[1]//2
    x=(np.arange(4*R+1)-2*R)/n
    table=np.exp(-2.*s*s*x*x)
    L=next_fast_len(len(x))
    W=fft(table,L,workers=1)
    V=fft(v,L,axis=1,workers=1)
    B=(V*W.conj())@V.T/L
    if abs(B.imag).max()>1.e-11*(1.+abs(B.real).max()):
        raise ArithmeticError('Unexpected imaginary covariance')
    return .5*(B.real+B.real.T)


def clock_matrix(D,d,details=False):
    A,k=coefficients_at_kicks(D,d)
    s=clock_std(d)
    v=aggregate(A,k,s)
    U=raw(A,k,s)
    E=mean_product(v,s,len(A))
    P=U-E
    if np.linalg.eigvalsh(P).min()<-1.e-10:raise ArithmeticError('Invalid bridge covariance')
    return (P,U,E,v)if details else P


def design(z,t,d):
    if z.shape!=(1,2) or t.shape!=(1,2):raise ValueError('One fixed design required')
    g=prepare(z,t,d)
    D=vectorize(coefficients(g,t,d))
    C=heat_cov(g,d)
    P=clock_matrix(D[0],d)[None]
    r=g['pos'][:,-1]
    L,W=frame(r,C+P)
    from phaseop import stack
    bias=noiseless(z,t,d)-stack(r)
    a=dict(z=z,t=t,last=r,D=D,heatcov=C,phasecov=P,L=L,W=W,bias=bias)
    return g,a


def check():
    rows=[]
    for K in (1,4,12):
        for m in (1,2,3):
            for j,nu in enumerate((0.,.03,1.5,3.)):
                d=Spec(m=m,K=K,tau=.48,nu=nu,heat=np.sqrt(2./K))
                seed=3187890000+100*K+10*m+j
                z,t=conditions(1,seed)
                g=prepare(z,t,d)
                D=vectorize(coefficients(g,t,d))[0]
                P,U,E,v=clock_matrix(D,d,True)
                exact=D@phase_cov(d)@D.T
                delta=abs(P-exact).max()
                angles=np.linspace(-6.,6.,51)
                idx=np.arange(v.shape[1])-v.shape[1]//2
                curve=np.exp((2j/(K*S))*angles[:,None]*idx)@v.T
                err=abs(curve-fast_curve(d,angles)@D.T).max()
                # Check both terms directly from pairwise Gaussian exponents.
                A,k=coefficients_at_kicks(D,d)
                Y=A.reshape(-1,4)
                s=clock_std(d)
                r=np.repeat(np.arange(K*S)/(K*S),len(k))
                l=np.tile(k,K*S)
                rank1=r*l*l
                M=-2.*s*s*(rank1[:,None]+rank1[None,:])
                pair=l[:,None]*l[None,:]
                eval0=lambda B:(Y.T@np.exp(M-4.*s*s*pair*B)@Y).real
                terms=0.
                if K<=4:
                    terms=max(abs(eval0(np.minimum(r[:,None],r))-U).max(),
                              abs(eval0(r[:,None]*r)-E).max())
                assert max(delta,err,terms)<1.e-10
                rows.append(dict(K=K,m=m,nu=nu,seed=seed,difference=delta,
                                 curve=err,terms=terms,scale=abs(P).max()))
    save('gramaudit_phase_fast_check',rows)
    print({k:max(r[k]for r in rows)for k in ('difference','curve','terms')},flush=True)


def timing():
    rows=[]
    seed=3187891400
    z,t=conditions(1,seed)
    for K in (8,16,32,64,128,256,512):
        d=Spec(m=3,K=K,nu=1.,tau=.48,heat=np.sqrt(2./K))
        g=prepare(z,t,d)
        D=vectorize(coefficients(g,t,d))[0]
        costs=[]
        for j in range(8):
            tic=time.perf_counter()
            P=clock_matrix(D,d)
            costs.append(time.perf_counter()-tic)
        old=delta=''
        if K<=32:
            phase_cov.cache_clear()
            tic=time.perf_counter()
            p=D@phase_cov(d)@D.T
            old=time.perf_counter()-tic
            delta=abs(P-p).max()
            assert delta<1.e-10
            phase_cov.cache_clear()
        value=dict(seed=seed,K=K,m=d.m,N=K*S,fast=np.median(costs[1:]),
                   explicit=old,diff=delta,scale=abs(P).max())
        print(value,flush=True)
        rows.append(value)
    save('gramaudit_phase_fast_timing',rows)


if __name__=='__main__':
    check()
    timing()
