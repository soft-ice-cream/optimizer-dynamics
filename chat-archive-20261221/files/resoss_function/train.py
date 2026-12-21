"""Finite-window importance sampling on nonlinear networks. Train/validate/test are separate."""
import os
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[name]='1'
import sys,time,csv,functools
from pathlib import Path
import numpy as np
# Lazy dataset imports let the CUDA diagnostic reuse the math functions.
P=Path(__file__).resolve().parent
OUT=P/'out'
OUT.mkdir(exist_ok=True)
DSETS=('digits','wdbc','diabetes')
GRIDS=((.01,.03,.06,.12,.18),(.001,.003,.01,.03,.09),(.0003,.001,.003,.01,.03))
ADAM=(.0005,.0015,.005,.015,.045)
METHODS=('uniform','shuffle','resid','norm','one','finite','phase','adam')
B=16
L=16
WIDTH=16
MOM=.9
RANK=64
def save(name,table):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8')as f:return list(csv.DictReader(f))
@functools.lru_cache(None)
def source(task):
    from sklearn import datasets
    if task==0:return datasets.load_digits(return_X_y=True)
    if task==1:return datasets.load_breast_cancer(return_X_y=True)
    return datasets.load_diabetes(return_X_y=True,scaled=False)
def split(task,r):
    from sklearn.model_selection import train_test_split
    x,y=source(task)
    seed=8874600+task*50000+r*7
    ids=np.arange(len(x))
    a,c=train_test_split(ids,test_size=.2,stratify=y if task<2 else None,random_state=seed)
    a,b=train_test_split(a,test_size=.25,stratify=y[a] if task<2 else None,random_state=seed+1)
    assert not(set(a)&set(b)or set(b)&set(c)or set(a)&set(c))
    if task==0:x=x/16.
    else:x=(x-x[a].mean(0))/np.maximum(x[a].std(0),1.e-12)
    if task==0:y=np.eye(10)[y]
    elif task==1:y=y.astype(float)[:,None]
    else:y=((y-y[a].mean())/y[a].std())[:,None]
    x=np.c_[x,np.ones(len(x))]
    return tuple((x[i],y[i])for i in (a,b,c))
def setup(x,y,rng):
    d=x.shape[1]-1;c=y.shape[1]
    U=np.vstack((rng.normal(size=(d,WIDTH))*np.sqrt(2/(d+WIDTH)),np.zeros(WIDTH)))
    V=np.vstack((rng.normal(size=(WIDTH,c))*np.sqrt(2/(WIDTH+c)),np.zeros(c)))
    return U,V
def forward(task,x,y,U,V):
    h=np.tanh(x@U)
    z=h@V[:-1]+V[-1]
    if task==0:
        p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    elif task==1:p=.5+.5*np.tanh(.5*z)
    else:p=z
    return h,z,p,p-y
def score(task,z,y):
    if task==0:
        t=z-z.max(1,keepdims=True)
        loss=(np.log(np.exp(t).sum(1))-(t*y).sum(1)).mean()
        stat=(z.argmax(1)==y.argmax(1)).mean()
    elif task==1:
        loss=np.logaddexp(0,(1.-2*y)*z).mean()
        stat=((z>=0)==(y>0)).mean()
    else:
        loss=.5*np.mean((y-z)**2)
        stat=np.sqrt(2*loss)
    return loss,stat
def grad(x,h,d,V):
    return x.T@((d@V[:-1].T)*(1.-h*h)),np.vstack((h.T@d,d.sum(0)))
def response(lam,eta,mode='finite',length=L,beta=MOM,stats=False):
    # f = mean over 1..length of squared displacement response to a unit kick.
    a=1+beta-eta*lam
    prev=np.zeros_like(a);v=np.ones_like(a)
    f=np.zeros_like(a)
    if mode=='one':return np.ones_like(a)
    for _ in range(length):
        f+=v*v
        prev,v=v,a*v-beta*prev
    f/=length
    if mode=='finite' and not stats:return f
    theta=np.arccos(np.clip(a/(2*np.sqrt(beta)),-1,1))
    t=np.arange(1,length+1)
    weights=beta**(t-1)
    eps=abs(np.sum(weights*np.exp(2j*theta[:,None]*t),1))/weights.sum()
    ok=(abs(a)<2*np.sqrt(beta))&(eps<=.2)&(lam>0)
    avg=f.copy()
    avg[ok]=weights.mean()/(2*np.sin(theta[ok])**2)
    if stats:return f,avg,eps,ok
    return avg
def prob(d,mix=.25):
    return (1.-mix)*(d/d.sum())+mix/len(d) if d.sum()>0 else np.full(len(d),1/len(d))
def sketch(task,x,h,p,dh,d,V,rng,rank=RANK):
    # A[k] = J_s.T @ c_s / sqrt(rank), where E c_s c_s^T = C_s.
    j=rng.integers(len(x),size=rank)
    if task==0:
        v=np.sqrt(p[j])*(2*rng.integers(2,size=(rank,p.shape[1]))-1)
        v-=p[j]*v.sum(1,keepdims=True)
    elif task==1:v=np.sqrt(p[j]*(1.-p[j]))
    else:v=np.ones((rank,1))
    v/=np.sqrt(rank)
    a=(v@V[:-1].T)*(1.-h[j]*h[j])
    cross=(x@x[j].T)*(dh@a.T)+(1.+h@h[j].T)*(d@v.T)
    gram=(x[j]@x[j].T)*(a@a.T)+(1.+h[j]@h[j].T)*(v@v.T)
    return gram,cross,j,v
def scores(task,x,y,U,V,kind,eta,rng):
    h,_,p,d=forward(task,x,y,U,V)
    if kind=='resid':return np.linalg.norm(d,axis=1)
    dh=(d@V[:-1].T)*(1-h*h)
    if kind=='norm':
        return np.sqrt((dh*dh).sum(1)*(x*x).sum(1)+(d*d).sum(1)*(1+(h*h).sum(1)))
    a,cross,*_=sketch(task,x,h,p,dh,d,V,rng)
    if kind=='one':return np.linalg.norm(cross,axis=1)
    lam,w=np.linalg.eigh(a)
    f=response(np.maximum(lam,0.),eta,kind)
    return np.sqrt(((cross@w)**2)@f)
def stepcount(task):return 384 if task==0 else 192
def run(task,train,ev,r,seedid,kind,eta,record=False,curve=False,limit=None,decay=False):
    x,y=train
    n=len(x);steps=stepcount(task) if limit is None else limit
    initial_eta=eta
    seed=49721000+task*1000000+r*2000+seedid*10
    U,V=setup(x,y,np.random.default_rng(seed))
    rng=np.random.default_rng(seed+1)
    aux=np.random.default_rng(seed+2)
    if kind in ('shuffle','adam'):
        seq=np.concatenate([rng.permutation(n) for i in range((B*steps+n-1)//n)])[:steps*B].reshape(steps,B)
    else:unif=rng.random((steps,B))
    vU=np.zeros_like(U);vV=np.zeros_like(V)
    sU=vU.copy();sV=vV.copy()
    pre=time.perf_counter();scoring=0.
    hist=[]
    for t in range(steps):
        if decay:eta=initial_eta*(.01+.495*(1.+np.cos(np.pi*t/(steps-1))))
        if record and t in (0,steps//3,steps-L):
            np.savez(OUT/f's_{task}_{r}_{t}.npz',task=task,r=r,step=t,eta=eta,U=U,V=V,vU=vU,vV=vV)
        if kind in ('shuffle','adam'):j=seq[t];w=1./B
        elif kind=='uniform':j=(n*unif[t]).astype(int);w=1./B
        else:
            if t%L==0:
                tick=time.perf_counter()
                probs=prob(scores(task,x,y,U,V,kind,eta,aux))
                cumulative=probs.cumsum();cumulative[-1]=1.
                scoring+=time.perf_counter()-tick
            j=np.searchsorted(cumulative,unif[t])
            w=1./(B*n*probs[j,None])
        h,_,_,d=forward(task,x[j],y[j],U,V)
        gu,gv=grad(x[j],h,d*w,V)
        if kind=='adam':
            vU=.9*vU+.1*gu;vV=.9*vV+.1*gv
            sU=.999*sU+.001*gu*gu;sV=.999*sV+.001*gv*gv
            correction=eta/(1.-.9**(t+1))
            U-=correction*vU/(np.sqrt(sU/(1-.999**(t+1)))+1.e-8)
            V-=correction*vV/(np.sqrt(sV/(1-.999**(t+1)))+1.e-8)
        else:
            vU=MOM*vU-eta*gu;vV=MOM*vV-eta*gv
            U+=vU;V+=vV
        if curve and (t+1)%L==0:
            hist.append((t+1,time.perf_counter()-pre,*score(task,forward(task,*ev,U,V)[1],ev[1])))
    runtime=time.perf_counter()-pre
    tr=score(task,forward(task,x,y,U,V)[1],y)[0]
    loss,extra=score(task,forward(task,*ev,U,V)[1],ev[1])
    assert np.isfinite([loss,extra,tr]).all()
    return dict(loss=loss,stat=extra,train=tr,runtime=runtime,scoring=scoring),hist
def sweep(w,total):
    results=[];tune=[]
    tic=time.perf_counter()
    for r in range(w,20,total):
        for task in range(3):
            train,valid,test=split(task,r)
            for kind in METHODS:
                grid=ADAM if kind=='adam' else GRIDS[task]
                tag=dict(task=task,r=r,method=kind)
                costs=[]
                for eta in grid:
                    pair=[run(task,train,valid,r,q,kind,eta)[0]['loss'] for q in (0,1)]
                    costs.append(np.mean(pair))
                    tune.append(dict(**tag,eta=eta,val0=pair[0],val1=pair[1],val=costs[-1]))
                i=int(np.argmin(costs));eta=grid[i]
                last=run(task,train,test,r,2,kind,eta,record=(r<4 and kind=='uniform'))[0]
                results.append(dict(**tag,eta=eta,val=costs[i],**last))
            print(r,task,round(time.perf_counter()-tic,1),flush=True)
        save(f'tune_{w}',tune);save(f'final_{w}',results)
if __name__=='__main__':sweep(*map(int,sys.argv[1:]))
