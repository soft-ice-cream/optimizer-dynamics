"""Generate new checkpoints. Uses only training examples after the split."""
import sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'resoss_training'))
import states as st
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.sparse.linalg import LinearOperator,eigsh
OUT=P/'out'
OUT.mkdir(exist_ok=True)
R=20
def data():
    x,y=load_digits(return_X_y=True)
    x=np.c_[x/16.,np.ones(len(x))]
    a,b=train_test_split(np.arange(len(x)),test_size=.2,random_state=741951,stratify=y)
    assert not set(a)&set(b)
    y=np.eye(10)[y]
    return x[a],y[a],x[b],y[b],a,b
def modes(t,x,y,seed):
    g,base=st.base(t,x,y)
    def hv(v):return st.derivative(v,base,x)[0]
    op=LinearOperator((st.DIM,st.DIM),matvec=hv,dtype=np.float64)
    w=np.random.default_rng(seed).normal(size=len(t))
    s,u=eigsh(op,k=8,which='LA',v0=w,tol=2e-9)
    s=s[::-1].copy();u=u[:,::-1].copy()
    assert np.allclose(u.T@u,np.eye(8),atol=1e-10)
    assert np.linalg.norm(np.column_stack([hv(a)for a in u.T])-u*s)<1e-6
    return s,u
def run():
    x,y,xt,yt,a,b=data()
    np.savez(OUT/'digits.npz',x=x,y=y,xt=xt,yt=yt,train_index=a,test_index=b)
    for r in range(R):
        for m,(beta,eta) in enumerate(st.G):
            rng=np.random.default_rng(9314220+r)
            t=st.init(rng)
            v=np.zeros_like(t)
            for k in range(1,max(st.CHECK)+1):
                idx=rng.integers(len(x),size=st.B)
                v=beta*v-eta*st.base(t,x[idx],y[idx])[0]
                t=t+v
                if k in st.CHECK:
                    seed=31000000+10000*r+1000*m+k
                    lam,U=modes(t,x,y,seed+12000000)
                    np.savez(OUT/f's_{r}_{m}_{k}.npz',r=r,m=m,k=k,seed=seed,
                             beta=beta,eta=eta,t=t,v=v,U=U,lam=lam)
        print(r,flush=True)
if __name__=='__main__':run()
