"""Frozen GGN mean-square thresholds. CUDA for large matrix-free operators."""
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import csv,sys,time
from pathlib import Path
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/'resoss_function'))
from spectrum import build
torch.set_num_threads(1)
if hasattr(torch.backends.cuda.matmul,'fp32_precision'):torch.backends.cuda.matmul.fp32_precision='ieee'
else:torch.set_float32_matmul_precision('highest')
DEV='cuda' if torch.cuda.is_available() else 'cpu'
PRE=ROOT.parent/'resoss_function'/'out'
BETAS=(.9,.5,.98)
B=16
def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
def getstate(key):
    with np.load(PRE/f's_{key}.npz') as f,np.load(PRE/f'probe_{key}.npz') as g:
        return int(f['task']),float(f['eta']),g['x'],g['y'],[f[u]for u in ('U','V','vU','vV')]
def features(key):
    task,eta,x,y,(U,V,*_)=getstate(key)
    _,M,_=build(task,x,y,U,V)
    n,c=y.shape
    H=M.T@M/n
    l,W=np.linalg.eigh(H)
    keep=l>l[-1]*1e-10
    li=l[keep]
    Q=(M@W[:,keep]).reshape(n,c,-1)
    return li,Q,W[:,keep]
def proj(v,w):
    return torch.sum(v*w)
class Model:
    def __init__(self,l,Q,b=B,dtype=torch.float32,device=DEV):
        self.dtype=dtype;self.dev=device
        self.n,self.c,self.p=Q.shape
        self.b=b
        self.q=torch.as_tensor(Q,dtype=dtype,device=device)
        self.f=self.q.flatten(0,1)
        self.lam=l
        v=torch.as_tensor(l,dtype=dtype,device=device)
        self.v=v
        self.ell=(v+v[:,None])
        self.root=self.ell.rsqrt()
        self.G=(v[:,None]-v).square()/self.ell
        self.H=v[:,None]*v/self.ell
        self.init()
    def init(self):
        # Sum of squared entries of per-example H_i - H, in the H basis.
        Q=self.q
        d=torch.zeros_like(self.G)
        for q in Q.split(48):
            m=q.transpose(1,2)@q
            m.diagonal(dim1=1,dim2=2).sub_(self.v)
            d+=m.square_().sum(0)
        self.Sdiag=(d/(self.n*self.b)).cpu().numpy().astype(float)
        l=self.lam
        self.energy=self.Sdiag/(2*np.sqrt(l*l[:,None]))
        block=Q@Q.transpose(1,2)
        esq=(self.f.T@(block@Q).flatten(0,1))/self.n
        esq.diagonal().sub_(self.v**2)
        upper=(esq/(self.v[:,None]*self.v).sqrt()/(2*self.b)).cpu().numpy().astype(float)
        self.upper=(upper+upper.T)*.5
    def apply_noise_uncentred(self,x):
        blocks=(self.f@(x*self.root)).view(self.n,self.c,self.p)@self.q.transpose(1,2)
        s=self.f.T@(blocks@self.q).flatten(0,1)
        return (s+s.T)*(.5/(self.n*self.b))*self.root
    def energy_basis(self,beta):
        c=(1-beta)/(1+beta)
        est=self.energy.copy()
        est[np.diag_indices(len(est))]+=c*self.lam/2
        val,E=np.linalg.eigh(est)
        return val[-1],np.abs(E[:,-1]),est
    def solve(self,beta,mask=None,tol=1.5e-5,steps=100,extra=None):
        # Locally optimal preconditioned Rayleigh-Ritz. X is sqrt(L) times the covariance.
        c=(1-beta)/(1+beta)
        penalty=(beta/(1-beta*beta))*self.G
        det=(c-1/self.b)*self.H-penalty
        if extra is not None:det=extra-self.H/self.b
        base,v,_=self.energy_basis(beta)
        x=torch.diag(torch.as_tensor(v,dtype=self.dtype,device=self.dev))
        def act(z):
            ans=self.apply_noise_uncentred(z)+det*z
            if mask is not None:ans=ans*mask
            return ans
        ax=act(x)
        prev=None
        for it in range(1,steps+1):
            val=proj(x,ax)/proj(x,x)
            r=ax-val*x
            rel=(proj(r,r).sqrt()/val.abs()).item()
            if rel<tol or it==steps:break
            p=r/(penalty+val.abs())
            p=p-proj(p,x)*x
            p=p/proj(p,p).sqrt()
            ap=act(p)
            basis=[x,p];av=[ax,ap]
            if prev is not None:
                a0,a1=proj(prev,x),proj(prev,p)
                v=prev-a0*x-a1*p
                nv=proj(v,v).sqrt()
                if nv.item()>1.e-4:
                    basis.append(v/nv);av.append((aprev-a0*ax-a1*ap)/nv)
            small=torch.stack([proj(u,w) for u in basis for w in av]).view(len(av),len(av))
            h=small.cpu().numpy().astype(float)
            coef=np.linalg.eigh((h+h.T)*.5)[1][:,-1]
            # Keep the preceding iterate as the conjugate direction.
            prev,aprev=x,ax
            x=sum(float(a)*v for a,v in zip(coef,basis))
            x=x/proj(x,x).sqrt()
            ax=act(x)
        return val.item(),rel,it,x
    def estimates(self,beta,partial=False):
        c=(1-beta)/(1+beta)
        base,v,A=self.energy_basis(beta)
        upper=np.linalg.eigvalsh(self.upper+np.diag(c*self.lam/2))[-1]
        scalar=A.diagonal().max()
        det=c*self.lam[-1]/2
        trace=det+self.lam.sum()/(2*self.b)
        full,rel,it,x=self.solve(beta)
        assert full>=base*(1-1e-4) and full<=upper*(1+1.e-3),(base,full,upper)
        crit={m:(1-beta)/y for m,y in dict(det=det,single=scalar,energy=base,full=full,trace=trace,bound=upper).items()}
        stat=dict(beta=beta,**crit,it=it,res=rel,neff=1/(v**4).sum(),gap=full/base-1,
                  off=1.-proj(x.diagonal(),x.diagonal()).item())
        if partial:
            u,j=np.triu_indices(self.p,1)
            count=max(1,round(len(u)*.05))
            g=self.G.cpu().numpy()[u,j]
            for tag,ids in [('near',np.argpartition(g,count-1)[:count]),
                              ('random',np.random.default_rng(752829+self.p).choice(len(g),size=count,replace=False))]:
                mask=np.eye(self.p,dtype=bool)
                mask[u[ids],j[ids]]=True
                mask|=mask.T.copy()
                threshold,r,k,_=self.solve(beta,torch.as_tensor(mask,device=self.dev))
                stat.update({tag:(1-beta)/threshold,tag+'_res':r,tag+'_steps':k})
        else:
            for tag in ('near','random'):stat.update({tag:'',tag+'_res':'',tag+'_steps':''})
        return stat
def main(begin,end):
    start=time.perf_counter()
    with (PRE/'spectrum.csv').open(encoding='utf8') as f:info=list(csv.DictReader(f))
    print(DEV,flush=True)
    for j in range(begin,end):
        a=info[j];task,r,t=map(int,[a['task'],a['r'],a['t']])
        key=f'{task}_{r}_{t}'
        l,Q,_=features(key)
        print(j,key,len(l),'features',round(time.perf_counter()-start,2),flush=True)
        assert abs(l[-1]-float(a['lmax']))<1e-7
        obj=Model(l,Q,dtype=torch.float32 if task==0 else torch.float64)
        rows=[]
        for beta in BETAS:
            item=obj.estimates(beta,j%3==1 and beta==.9)
            rows.append(dict(j=j,task=task,r=r,t=t,eta=float(a['eta']),rank=len(l),lmax=l[-1],tr=l.sum(),**item))
            print(' ',beta,'gap %.4g'%item['gap'],'res %.3g'%item['res'],item['it'],round(time.perf_counter()-start,2),flush=True)
        save(OUT/f'b_{j}.csv',rows)
if __name__=='__main__': main(*map(int,sys.argv[1:]))
