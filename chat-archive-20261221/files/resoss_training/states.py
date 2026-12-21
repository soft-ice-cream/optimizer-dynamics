"""Small empirical local heavy-ball diagnostic, exact derivatives in double precision."""
import os
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
import sys,time
from pathlib import Path
from scipy.sparse.linalg import LinearOperator,eigsh
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
P=Path(__file__).resolve().parent
OUT=P/'out'
OUT.mkdir(exist_ok=True)
B=32
R=12
H=32
N=128
W=24
G=((.90,.05),(.99,.005),(.99,.05))
CHECK=(50,250,750)
L1=65*W
DIM=L1+(W+1)*10
def data():
    x,y=load_digits(return_X_y=True)
    x=np.c_[x/16.,np.ones(len(x))]
    a,b=train_test_split(np.arange(len(x)),test_size=.20,random_state=419,stratify=y)
    y=np.eye(10)[y]
    return x[a],y[a],x[b],y[b]
def unpack(t):
    return t[:L1].reshape(65,W),t[L1:].reshape(W+1,10)
def init(rng):
    return np.r_[rng.normal(0,np.sqrt(2/(64+W)),(64,W)).ravel(),np.zeros(W),
                 rng.normal(0,np.sqrt(2/(W+10)),(W,10)).ravel(),np.zeros(10)]
def base(t,x,y):
    A,C=unpack(t)
    h=np.tanh(x@A)
    o=h@C[:-1]+C[-1]
    e=np.exp(o-o.max(1,keepdims=True))
    p=e/e.sum(1,keepdims=True)
    d=p-y
    f=1.-h*h
    g=(d@C[:-1].T)*f
    grad=np.r_[(x.T@g).ravel(),(h.T@d).ravel(),d.sum(0)]/len(x)
    return grad,(h,p,d,f,C,g)
def derivative(v,b,x):
    h,p,d,f,C,g=b
    U,V=unpack(v)
    dh=(x@U)*f
    do=dh@C[:-1]+h@V[:-1]+V[-1]
    dd=p*(do-(do*p).sum(1,keepdims=True))
    dg=(dd@C[:-1].T+d@V[:-1].T)*f-2*h*dh*(d@C[:-1].T)
    hv=np.r_[(x.T@dg).ravel(),(dh.T@d+h.T@dd).ravel(),dd.sum(0)]/len(x)
    return hv,(dh,do,dd,dg)
def curvature(t,x,y,warm):
    grad,b=base(t,x,y)
    def op(v):return derivative(v,b,x)[0]
    a,u=eigsh(LinearOperator((DIM,DIM),matvec=op,dtype=np.float64),k=2,which='LA',v0=warm,tol=1e-8)
    v=u[:,-1]
    hv,(dh,do,dd,dg)=derivative(v,b,x)
    h,p,d,f,C,g=b
    U,V=unpack(v)
    gi=(d*do).sum(1)
    hi=(dd*do).sum(1)+(d*(2*dh@V[:-1]+(-2*h*dh*(x@U))@C[:-1])).sum(1)
    assert abs(hi.mean()-a[-1])<1e-7 and abs(gi.mean()-grad@v)<1e-9
    assert np.linalg.norm(hv-a[-1]*v)<1e-6
    return a,v,gi,hi
def validate():
    x,y,_,_=data()
    rng=np.random.default_rng(7)
    t=init(rng)
    v=rng.normal(size=t.shape);v/=np.linalg.norm(v)
    e=1e-5
    a,u,gi,hi=curvature(t,x,y,v)
    g,b=base(t,x,y)
    for d in [v,u]:
        hv=derivative(d,b,x)[0]
        y0=(base(t+e*d,x,y)[0]-base(t-e*d,x,y)[0])/(2*e)
        print('HVP max error',abs(hv-y0).max())
        assert abs(hv-y0).max()<1e-7
    for j in (0,12,202):
        q,r=base(t,x[j:j+1],y[j:j+1])
        assert abs(gi[j]-q@u)<1e-10 and abs(hi[j]-derivative(u,r,x[j:j+1])[0]@u)<1e-10
    print('PASS')
def run(start,total):
    x,y,xt,yt=data()
    if start==0:np.savez(OUT/'data.npz',x=x,y=y,xt=xt,yt=yt)
    tic=time.perf_counter()
    for r in range(start,R,total):
        for m,(beta,eta) in enumerate(G):
            rng=np.random.default_rng(550110+r)
            t=init(rng)
            velocity=np.zeros_like(t)
            for k in range(1,max(CHECK)+1):
                idx=rng.integers(len(x),size=B)
                velocity=beta*velocity-eta*base(t,x[idx],y[idx])[0]
                t=t+velocity
                if k in CHECK:
                    warm=np.random.default_rng(66+r*1000+k).normal(size=t.shape)
                    a,u,gi,hi=curvature(t,x,y,warm)
                    np.savez(OUT/f'state_{r}_{m}_{k}.npz',t=t,v=velocity,vals=a,u=u,gi=gi,hi=hi,
                             beta=beta,eta=eta,r=r,m=m,k=k,seed=1800000+10000*r+1000*m+k)
        print(r,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':validate()
    else:run(*map(int,sys.argv[1:]))
