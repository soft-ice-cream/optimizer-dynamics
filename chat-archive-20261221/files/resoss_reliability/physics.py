"""Linear translation and rotation under stochastic forcing. Time unit second."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from pathlib import Path
from scipy.linalg import expm, solve_continuous_lyapunov

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
WORK=ROOT/'work'
for p in (OUT,WORK): p.mkdir(exist_ok=True)
N,H,FS=96,96,32
T=N+H
POS=[0.,.03,.1,.25,.5,1.]
PARS=dict(nominal=(1.15,1.61,.90,.18,.12),shift=(1.15*1.06,1.61*.96,.7,.27,.18))
DAMP=np.array([.045,.065])
SEEDS={'train':610120,'val':714828,'nominal':2013101,'shift':2810601}
def system(panel='nominal',sign=1):
    f1,f2,rho,sa,sr=PARS[panel] if isinstance(panel,str) else panel
    w=2*np.pi*np.array([f1,f2])
    A=np.zeros((4,4))
    A[:2,2:]=np.eye(2)
    A[2:,:2]=-np.diag(w*w)
    A[2:,2:]=-np.diag(2*DAMP*w)
    # Unit unconditional variance in each displacement, unequal spectral scales.
    g=np.sqrt(4*DAMP*w**3)
    D=np.zeros_like(A)
    D[2:,2:]=np.outer(g,g)*np.array([[1,rho*sign],[rho*sign,1]])
    P=solve_continuous_lyapunov(A,-D)
    F=expm(A/FS)
    Q=P-F@P@F.T
    P=(P+P.T)*.5
    Q=(Q+Q.T)*.5
    assert np.min(np.linalg.eigvalsh(Q))>0 and np.allclose(P[:2,:2].diagonal(),1)
    return F,Q,P,sa,sr

def drivers(seed,n,panel):
    """Two worlds share history, standardized increments, sensor errors.
    Cholesky in z,v_z,r,v_r order preserves z exactly under opposite signs.
    """
    rng=np.random.default_rng(seed)
    F,Q,P,sa,sr=system(panel,1)
    perm=np.array([0,2,1,3])
    def chol(q):
        return np.linalg.cholesky(q[np.ix_(perm,perm)])[perm,:]
    Wplus=chol(Q)
    Wminus=chol(system(panel,-1)[1])
    # Equal marginal covariances; remove round-off from two Lyapunov solves.
    assert np.allclose(Wminus[::2],Wplus[::2],rtol=1.e-11,atol=1.e-13)
    Wminus[::2]=Wplus[::2]
    common=rng.normal(size=(T,n,4))
    z=np.empty((T,n,4))
    z[0]=common[0]@chol(P).T
    for i in range(1,T):z[i]=z[i-1]@F.T+common[i]@Wplus.T
    alt=z.copy()
    for i in range(N,T):alt[i]=alt[i-1]@F.T+common[i]@Wminus.T
    assert np.array_equal(z[:,:,0],alt[:,:,0])
    assert np.array_equal(z[:N],alt[:N])
    def paired_noise(s,t):
        return np.tile(rng.standard_normal((t,n))*s,(1,2))
    states=np.concatenate((z[:,:,:2],alt[:,:,:2]),axis=1)
    return states[:,:,0],states[:,:,1],paired_noise(sa,T),paired_noise(sr,N)

def observations(dr,pos):
    z,r,v,u=dr
    return z+pos*r+v,r[:N]+u,r[N:]

def history(aux,rpre,pos,own=False,spec='nominal',evidence=False):
    F,Q,P,sa,sr=system(spec)
    C=np.array([[1.,pos,0,0],[0.,1.,0.,0.]])[int(own):]
    R=np.diag([sa**2,sr**2])[int(own):,int(own):]
    m=np.zeros((aux.shape[1],4))
    ll=np.zeros(aux.shape[1])
    for j in range(N):
        if j>0:
            m=m@F.T
            P=F@P@F.T+Q
        S=C@P@C.T+R
        inv=np.linalg.inv(S)
        G=P@C.T@inv
        y=np.column_stack((aux[j],rpre[j]))[:,int(own):]
        e=y-m@C.T
        if evidence: ll-=.5*(np.linalg.slogdet(S)[1]+((e@inv)*e).sum(1))
        m+=e@G.T
        P-=G@C@P
        P=(P+P.T)/2
    return (m,P,ll) if evidence else (m,P)

def conditional(hist,aux,pos,sign=1,update=True,spec='nominal'):
    F,Q,_,sa,sr=system(spec,sign=sign)
    h=np.array([1.,pos,0.,0.])
    m,P=hist
    means=np.empty_like(aux[N:])
    ll=np.zeros_like(means)
    var=np.empty(H)
    for j in range(H):
        m=m@F.T
        P=F@P@F.T+Q
        if update:
            S=h@P@h+sa**2
            G=(P@h)/S
            e=aux[N+j]-m@h
            ll[j]=-.5*(np.log(S)+e**2/S)
            m+=e[:,None]*G
            P-=np.outer(G,G)*S
        means[j]=m[:,1]
        var[j]=P[1,1]
    assert np.min(var)>0 and np.isfinite(means).all()
    return means,var[:,None],ll.cumsum(axis=0)

def nn_data():
    for part,n in [('train',1536),('val',256),('nominal',1024),('shift',1024)]:
        inputs=[];targets=[]
        for i,pos in enumerate(POS):
            seed=SEEDS[part]+(i*17 if part in ('train','val') else 0)
            dr=drivers(seed,n,'shift' if part=='shift' else 'nominal')
            a,r,y=observations(dr,pos)
            X=np.zeros((2*n,T,4),np.float32)
            X[:,:,0]=a.T
            X[:,:N,1]=r.T
            X[:,:N,2]=1
            X[:,:,3]=pos
            inputs.append(X)
            targets.append(y.T.astype('f'))
        np.savez(WORK/f'{part}.npz',x=np.stack(inputs),y=np.stack(targets))
        print(part,len(inputs),n,flush=True)
if __name__=='__main__':nn_data()
