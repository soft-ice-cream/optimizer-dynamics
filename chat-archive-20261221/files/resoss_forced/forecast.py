"""All-parameter GGN. Finite-time forced covariance via a backward quadratic form."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys,time,csv
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
sys.path.insert(0,str(ROOT.parent/'resoss_function'))
from spectrum import build
from probe import DEV,fwd,grad,ten,loss
B=16
T=8
MOM=.5
RAT=np.array([.05,.1,.2,.4,1.])
BASE=((2**(-.5),.25),(.5,.125),(2**(-3.5),2**(-4.5)))
NAMES=('det','add','drive','energy','indep','full')
def save(path,rows):
    with path.open('w',encoding='utf8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def labels(begin,end):
    for r in range(begin,end):
        for task in range(3):
            for phase in (0,1): yield f'{task}_{r}_{phase}'
def base_features(data):
    # No validation or test data used by this code path.
    task=int(data['task']); x,y,U,V=[data[k]for k in ('x','y','U','V')]
    G,Q,_=build(task,x,y,U,V)
    n,c=y.shape
    # Keep the entire parameter space. Even flat directions may carry a velocity.
    lam,W=np.linalg.eigh(Q.T@Q/n)
    assert lam.min()>-1.e-8
    lam=np.maximum(lam,0)
    q=(Q@W).reshape(n,c,-1)
    h=G@W
    v=np.r_[data['a'].ravel(),data['b'].ravel()]@W
    return lam,q,h,v,W
def controls(h,eta):
    g=h.mean(0)
    power=g*g+((h-g)**2).mean(0)/B
    D=np.ones((len(RAT),len(g)))*eta
    D[:,-4:]*=RAT[:,None]
    norm=np.sqrt(D**2@power)
    E=D*norm[2]/norm[:,None]
    assert np.allclose(E**2@power,norm[2]**2)
    return np.vstack((D,E)),np.r_[norm,np.full(len(norm),norm[2])]
class Problem:
    def __init__(self,l,q,g,v,dtype,dev=DEV,b=B):
        self.b=b
        self.dtype=dtype
        self.n,self.c,self.p=q.shape
        def cast(x):return torch.as_tensor(x,device=dev,dtype=dtype)
        self.cast=cast
        self.q=cast(q)
        self.flat=self.q.flatten(0,1)
        self.l=cast(l)
        self.v=cast(v)
        self.g=cast(g.mean(0))
        self.u=cast(g-g.mean(0))
        self.v0=self.u.square().mean(0)/b
        self.V=self.energy_matrix()
    def energy_matrix(self):
        V=self.l.new_zeros(self.p,self.p)
        for q in self.q.split(32):
            s=q.transpose(1,2)@q
            s.diagonal(dim1=1,dim2=2).sub_(self.l)
            V+=s.square_().sum(0)
        return V/(self.n*self.b)
    def noise(self,M):
        block=(self.flat@M).view(self.n,self.c,self.p)@self.q.transpose(1,2)
        z=self.flat.T@(block@self.q).flatten(0,1)
        return ((z+z.T)*(.5/self.n)-self.l[:,None]*M*self.l)/self.b
    def mean_path(self,d,T):
        mu=torch.zeros_like(d)
        v=self.v
        positions=[mu]
        for _ in range(T):
            v=MOM*v-d*(self.g+self.l*mu)
            mu=mu+v
            positions.append(mu)
        path=torch.stack(positions)
        Y=path[:-1].T.contiguous()
        delta=(self.q.transpose(1,2)@(self.flat@Y).view(self.n,self.c,T))
        # subtract empirical mean to avoid amplification of tiny eigensolver roundoff
        delta=delta-delta.mean(0)
        return path,delta.permute(2,0,1).contiguous()
    def estimate(self,D,T=T):
        """Return L_T - L_0. X is the position block of the future loss Hessian / 2."""
        d=self.cast(D); b=MOM; l=self.l
        path,delta=self.mean_path(d,T)
        mean=path[-1]
        det=(mean*(self.g+.5*l*mean)).sum()
        cost={name:det.clone()for name in NAMES}
        a=1+b-d*l
        # diagonal upper-left blocks in energy-only and no-feedback recursions
        xd=.5*l;yd=xd*0;zd=xd*0
        X=torch.diag(xd);Y=torch.zeros_like(X);Z=torch.zeros_like(X)
        r=torch.ones_like(l);rp=r*0
        for t in range(T-1,-1,-1):
            f=self.u+delta[t]
            var=f.square().mean(0)/self.b
            deterministic=.5*l*(d*r).square()
            cost['add']+=deterministic@self.v0
            cost['drive']+=deterministic@var
            cost['energy']+=(xd*d.square())@var
            M=d[:,None]*X*d
            scale=1./(self.n*self.b)
            cost['full']+=((f@M)*f).sum()*scale
            # Sharing a batch vs independent gradient and curvature, with equal marginals.
            cost['indep']+=(((self.u@M)*self.u).sum()+((delta[t]@M)*delta[t]).sum())*scale
            if t==0:break
            N=self.noise(M)
            aux=a[:,None]*X+Y.T
            X,Y,Z=aux*a+a[:,None]*Y+Z+N,-b*aux,b*b*X
            X=.5*(X+X.T)
            xd,yd,zd=a*a*xd+2*a*yd+zd+self.V@(xd*d.square()),-b*(a*xd+yd),b*b*xd
            rp,r=r,a*r-b*rp
        return torch.stack(list(cost.values())).double().cpu().numpy()
def solve(key):
    with np.load(OUT/f'pref_{key}.npz')as data:
        task,r,phase=map(int,key.split('_'))
        l,q,h,v,W=base_features(data)
        U=W[:,-4:]
        D,rms=controls(h,BASE[task][phase])
    model=Problem(l,q,h,v,torch.float32 if task==0 else torch.float64)
    values=np.asarray([model.estimate(d)for d in D])
    assert np.isfinite(values).all()
    for i,j in ((1,0),(2,0),(3,2),(5,2)):
        assert np.all(values[:,i]>=values[:,j]-2.e-5*(1+abs(values[:,j])))
    assert np.allclose(values[2],values[7],atol=1e-5,rtol=5e-5)
    np.savez(OUT/f'pred_{key}.npz',U=U,values=values,eta=D[:,0],rms=rms,lmax=l[-1],
             pick=values.reshape(2,5,-1).argmin(1))
    return values
if __name__=='__main__':
    start=time.perf_counter()
    for k in labels(*map(int,sys.argv[1:])):
        ans=solve(k)
        print(k,ans[:5].argmin(0),round(time.perf_counter()-start,2),flush=True)
