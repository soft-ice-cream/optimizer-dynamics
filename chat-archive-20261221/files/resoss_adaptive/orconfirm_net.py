"""Fresh implementation of a bounded, odd/even conditional density head."""
from orconfirm_data import *
import period_readout as pr
from scipy.special import roots_legendre,expit,softmax,logsumexp
from functools import lru_cache
EPOCHS=12
BATCH_SIZE=128
STEPS=N*EPOCHS//BATCH_SIZE
CAP=2.

def standard(x):
    return dict(mean=x['even'].mean(0),sd=np.maximum(x['even'].std(axis=0),.001),
                width=np.sqrt(1.e-6+np.mean(x['odd']**2,axis=0)))
def pair(x,z):
    o=np.clip(x['odd']/z['width'],-5.,5.)
    e=np.clip((x['even']-z['mean'])/z['sd'],-5.,5.)
    return np.stack([np.column_stack([o,e]),np.column_stack([-o,e])],axis=1)
def head(x,z):
    if z is None:return np.zeros((len(x['odd']),2))
    h=pair(x,z)
    for j in range(3):
        a=h@z[f'w{j}'].T+z[f'b{j}']
        h=a*expit(a) if j<2 else a
    return float(z['cap'])*np.tanh(.5*(h[:,0,:]+h[:,1,:]*np.array([-1.,1.]))/float(z['cap']))*z['scale2']
def curve(x,theta):
    # Each clock contributes a quadratic in the actual physical coupling.
    p=np.clip(x['even'][:,8,None],1.e-12,1.-1.e-12)
    def logit(j):
        return theta*(x['odd'][:,j,None]-.5*theta*x['even'][:,j,None])
    return np.logaddexp(np.log1p(-p)+logit(5),np.log(p)+logit(6))
@lru_cache(None)
def rule(n):
    t,w=roots_legendre(n)
    return t,np.log(.5*w),np.stack([t,.5*(3*t*t-1.)])
def fitting(c):
    import torch
    from torch import nn
    d=load(cache(c))
    s=base(c)
    m,i,u=c
    assert (d['seed']==s and tuple(d['case'])==c and d['hash']==HASH)
    x=pr.features(d['y'],m,float(d['tau']))
    norm=standard(x)
    data=pair(x,norm)
    seed=s+3000
    rng=np.random.default_rng(s+3001)
    order=np.stack([rng.permutation(N)for _ in range(EPOCHS)]).reshape(-1,BATCH_SIZE)
    assert np.all(np.sort(order.reshape(EPOCHS,N),axis=1)==np.arange(N))
    cast=lambda a:torch.tensor(np.ascontiguousarray(a),dtype=torch.float32)
    h=cast(data)
    z,w,p=rule(32)
    integral=curve(x,AMP*z[None,:])+w
    hidden=softmax(integral,axis=1)@p.T
    shift=cast(integral)
    poly=cast(p)
    sign=cast([-1.,1.])
    out=dict(seed=s,case=c,hash=HASH,torch=str(torch.__version__),order_hash=hashlib.sha256(order.tobytes()).hexdigest(),
             checks=d['check'],keys=np.array(ALL),epochs=EPOCHS,batch=BATCH_SIZE,steps=STEPS)
    first=None
    for name in METHODS:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(h.shape[-1],24),nn.SiLU(),nn.Linear(24,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        if first is None:first=[a.detach().clone()for a in net.parameters()]
        assert all(torch.equal(a,b)for a,b in zip(first,net.parameters()))
        def predict(v):
            a,b=net(v).unbind(1)
            return CAP*torch.tanh((a+sign*b)*(.5/CAP))
        target=cast(d[name])
        optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.05)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=.00015)
        for idx in torch.as_tensor(order):
            optim.zero_grad(set_to_none=True)
            b=predict(h[idx])
            loss=(torch.logsumexp(shift[idx]+b@poly,dim=1)-(b*target[idx]).sum(1)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            optim.step()
            schedule.step()
        assert torch.isfinite(loss)
        zcfg=dict(**norm,m=m,tau=DURATIONS[i],amp=AMP,cap=CAP,scale2=np.ones(2),key=name,seed=seed,
                      method='exp2',residual=1,n=N,steps=STEPS,width_hidden=24)
        for j in range(3):
            zcfg[f'w{j}']=net[2*j].weight.detach().numpy().copy()
            zcfg[f'b{j}']=net[2*j].bias.detach().numpy().copy()
        with torch.no_grad():ref=predict(h).numpy()
        export=abs(head(x,zcfg)-ref).max()
        assert export<2.e-5
        zcfg.update(export=export,target_m2=(d[name]**2).mean(0),natural_gradient_m2=np.mean(np.sum((d[name]-hidden)**2,axis=1)))
        if name!='hard':zcfg['score_m2']=np.mean(d['score_'+name]**2)
        out[name]=zcfg
    dump(fitted(c),out)
def run(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for j,c in assigned(worker,total):
        if fitted(c).exists() or not cache(c).exists():continue
        t=time.perf_counter()
        fitting(c)
        if j%(6*total)<total:print(j,c,round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
