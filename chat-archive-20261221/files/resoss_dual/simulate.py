"""Generate complete measurement records and separate, hidden scoring targets."""
from pathlib import Path
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import numpy as np
from scipy.linalg import solve_continuous_lyapunov,expm
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
N=H=96
POS=np.array([0.,.03,.10,.25,.5,1.])
def oscillator(q,stress):
    f1,f2,rho,ns=q
    w=2*np.pi*np.array([1.15*f1,1.61*f2])
    z=np.array([.045,.065])*(1.55 if stress else 1.)
    A=np.block([[np.zeros((2,2)),np.eye(2)],[-np.diag(w*w),-np.diag(2*z*w)]])
    D=np.zeros((4,4))
    g=np.sqrt(4*z*w**3)
    D[2:,2:]=np.outer(g,g)*np.array([[1,rho],[rho,1]])
    P=solve_continuous_lyapunov(A,-D)
    F=expm(A/32)
    Q=P-F@P@F.T
    perm=[0,2,1,3]
    def chol(x):return np.linalg.cholesky((.5*(x+x.T))[np.ix_(perm,perm)])[perm]
    # With z before r in the Cholesky, reverse only their cross-covariance.
    main=chol(Q)
    other=main.copy()
    other[1::2,:2]*=-1
    return F,chol(P),main,other

def draw(seed,n,stress=False,balanced=False,*,node=False):
    """Keep the old random stream, adding a separate stream for gap sensor noise."""
    sequence=seed if isinstance(seed,np.random.SeedSequence) else np.random.SeedSequence(seed)
    words=np.atleast_1d(sequence.entropy).tolist()
    noise_rng=np.random.default_rng(np.random.SeedSequence(words+[91],spawn_key=sequence.spawn_key))
    rng=np.random.default_rng(sequence)
    low,high=([.83,.83,.35,1.1],[1.17,1.17,.90,1.9]) if stress else ([.92,.92,.65,.8],[1.08,1.08,.95,1.5])
    par=rng.uniform(low,high,size=(n,4))
    if balanced:
        assert n%6==0
        pos=rng.permutation(np.repeat(POS,n//6))
    else:pos=rng.choice(POS,n)
    # Do not skip the position draw on the dedicated nodal streams.
    if node:pos.fill(0.)
    mirror=rng.integers(0,2,n).astype(bool)
    post=np.where(mirror,-pos,pos)
    cut=np.choose(rng.integers(0,4,n),[np.zeros(n,int),rng.integers(1,48,n),rng.integers(48,96,n),np.full(n,H)])
    f,p,q,qm=[np.stack(v) for v in zip(*(oscillator(th,stress) for th in par))]
    def mv(M,x):return np.einsum('bij,bj->bi',M,x)
    state=mv(p,rng.normal(size=(n,4)))
    a=np.empty((n,N+H));r=np.empty_like(a)
    z=np.empty((n,H));bstar=np.empty_like(z)
    for j in range(N+H):
        if j:
            flipped=(j>=N+cut)[:,None,None]
            state=mv(f,state)+mv(np.where(flipped,qm,q),rng.normal(size=(n,4)))
        a[:,j]=state[:,0]+(pos if j<N else post)*state[:,1]+.18*par[:,3]*rng.normal(size=n)
        r[:,j]=state[:,1]
        if j==N-1:open_loop=state.copy()
        if j>=N:
            z[:,j-N]=state[:,0]
            open_loop=mv(f,open_loop)
            bstar[:,j-N]=open_loop[:,1]
    measured=r+.12*par[:,3,None]*rng.normal(size=r.shape)
    nu=.18*par[:,3,None]*noise_rng.normal(size=(n,H))
    w=.6*z+.8*r[:,N:]+nu
    dup=z+post[:,None]*r[:,N:]+nu
    record=dict(a=a,pre=measured[:,:N],pos=pos,y=measured[:,N:],w=w,dup=dup)
    truth=dict(clean=r[:,N:],mirror=mirror,cut=cut,par=par,bstar=bstar,z=z)
    return record,truth

