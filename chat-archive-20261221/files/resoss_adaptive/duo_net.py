"""One vector of five natural parameters for the joint posterior on a square."""
from duo_plan import *
from duo_obs import natural,constant
from duo_moments import poly,grid
import period_readout as pr
import posterior_net as pn
from scipy.special import logsumexp,expit,softmax
SIGN=np.array([-1.,-1.,1.,1.,1.])
def coeff(x):
    mu=natural(x['s'],x['h'])
    prob=np.clip(x['p'],1.e-12,1.-1.e-12)
    off=constant(x['h'])+np.log(np.column_stack([1.-prob,prob]))
    return mu,off
def base(c,P,shared=True):
    co,off=c
    if shared:
        a=co[:,0]@P.T+off[:,0,None]
        b=co[:,1]@P.T+off[:,1,None]
    else:
        a=(co[:,0]*P).sum(1)+off[:,0]
        b=(co[:,1]*P).sum(1)+off[:,1]
    return np.logaddexp(a,b)
def output(v,cfg):
    h=pn.normals(v,cfg)
    for l in range(3):
        h=h@cfg[f'w{l}'].T+cfg[f'b{l}']
        if l<2:h*=expit(h)
    raw=.5*(h[:,0]+SIGN*h[:,1])
    cap=float(cfg['cap'])
    return cap*np.tanh(raw/cap)
def select(d,n):
    return {k:v[:n]if isinstance(v,np.ndarray)and v.ndim else({j:p[:n]for j,p in v.items()}if k=='y'else v)
           for k,v in d.items()}
def fit(data,key,seed,n=N,steps=200,width=32,residual=True,cap=2.,nodes=14,lr=.003,bs=128,wd=.05):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    x={k:v[:n]for k,v in data['y'].items()}
    cfg=dict(**pr.norm(x),key=key,m=int(data['m']),amp=AMP,tau=float(data['tau']),
             seed=seed,n=n,steps=steps,width_hidden=width,cap=cap,nodes=nodes,lr=lr,bs=bs,wd=wd,residual=int(residual))
    y=data['label_'+key][:n]
    assert y.shape==(n,5)
    make=lambda z:torch.tensor(np.ascontiguousarray(z),dtype=torch.float32)
    h=make(pn.normals(x,cfg))
    z,w=grid(nodes);feature=poly(z)
    P=make(feature.T)
    lp=make(np.log(w)[None,:]+(base(coeff(x),feature)if residual else np.zeros((n,len(z)))))
    target=make(y);sign=make(SIGN)
    model=nn.Sequential(nn.Linear(h.shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,5))
    if residual:
        nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.05)
    ids=np.random.default_rng(seed+1).integers(n,size=(steps,bs))
    def pred(idx):
        r=model(h[idx])
        return cap*torch.tanh(.5*(r[:,0]+r[:,1]*sign)/cap)
    for i in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        a=pred(i)
        loss=(torch.logsumexp(lp[i]+a@P,dim=1)-(a*target[i]).sum(1)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step();sch.step()
    for l in range(3):
        cfg[f'w{l}']=model[2*l].weight.detach().numpy().copy()
        cfg[f'b{l}']=model[2*l].bias.detach().numpy().copy()
    with torch.no_grad():r=pred(slice(0,128)).numpy()
    y=output({k:v[:128]for k,v in x.items()},cfg)
    cfg.update(export=float(abs(r-y).max()),unique=len(np.unique(ids)))
    assert cfg['export']<2.e-5
    return cfg
def evaluation(x,theta=None,nodes=18,triangles=True):
    """Precompute the same analytic base for comparing all trained residuals."""
    co=coeff(x)
    t,w=grid(nodes,triangles);P=poly(t)
    b=base(co,P)
    sample=None if theta is None else poly(theta/AMP)
    return dict(t=t,w=w,P=P,lp=b,logw=np.log(w),measure=sample,hard=base(co,sample,False)if theta is not None else None,
              triangles=triangles)
def evaluate(x,cfg,cache,batch=256):
    n=len(x['p'])
    residual=cfg is None or bool(cfg['residual'])
    a=np.zeros((n,5))if cfg is None else output(x,cfg)
    raw=cache['measure']
    out=[]
    for j in range(0,n,batch):
        i=slice(j,j+batch)
        val=a[i]@cache['P'].T+cache['logw']
        if residual:val+=cache['lp'][i]
        Z=logsumexp(val,axis=1)
        w=np.exp(val-Z[:,None])
        hard=np.zeros(len(w)) if raw is None else (a[i]*raw[i]).sum(1)+(cache['hard'][i] if residual else 0.)-Z
        avg=AMP*(w@cache['t'])
        pr=w[:,:w.shape[1]//2].sum(1)if cache['triangles']else np.full(len(w),.5)
        out.append(np.column_stack([hard,avg,pr]))
    return np.concatenate(out)
def predict(measurement,cfg,nodes=24):
    from duo_obs import features
    x=features(measurement,int(cfg['m']),float(cfg['tau']))
    y=evaluate(x,cfg,evaluation(x,nodes=nodes))
    return dict(mean=y[:,1:3],direction=y[:,3],contrast=(y[:,2]-y[:,1])*.5)
def metrics(val,t):
    from scipy.stats import rankdata
    gain=val[:,0]
    delta=val[:,1:3]-t
    v=t[:,1]>t[:,0]
    p=np.clip(val[:,3],1.e-12,1.-1.e-12)
    ce=-np.where(v,np.log(p),np.log1p(-p))
    k=v.sum()
    auc=(rankdata(p)[v].sum()-k*(k+1.)/2.)/(k*(len(p)-k))
    return dict(gain=gain.mean(),std=gain.std(ddof=1),mse=(delta**2).mean(),
        contrast=np.mean(.25*(delta[:,1]-delta[:,0])**2),common=np.mean(.25*(delta[:,1]+delta[:,0])**2),
        direction=ce.mean(),brier=np.mean((v-p)**2),acc=np.mean((p>.5)==v),auc=auc,bias=np.mean(p-v))
def trial(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for j,(m,u)in enumerate(DEV):
        if j%total!=worker or not path(m,u,True).exists():continue
        tr=read_data(m,u,True,True)
        te=read_data(m,u,False,True)
        ts=time.perf_counter()
        cache=evaluation(te['y'],te['theta'],nodes=12)
        ev=lambda cfg:metrics(evaluate(te['y'],cfg,cache),te['theta'])
        ref=ev(None)
        rows.append(dict(m=m,u=u,key='analytic',n=0,steps=0,residual=1,seconds=0.,**ref))
        cases=[(k,N,200,True)for k in ('local','local4','local2','hard','teacher','prior','rb','path','heat','wrong',
                 'weak','heatFixed','pathFixed')]
        cases+=[(k,n,s,True)for k in ('hard','rb')for n in (4096,8192)for s in (120,240,360)]
        cases+=[(k,N,s,True)for k in ('local','local4','teacher')for s in (100,320,480)]
        cases+=[(k,n,320,False)for k,n in [('local',N),('local4',N),('hard',8192),('rb',8192)]]
        for k,n,steps,res in cases:
            begin=time.perf_counter()
            cfg=fit(tr,k,int(tr['seed'])+5000,n=n,steps=steps,residual=res,cap=2. if res else 12.)
            elapsed=time.perf_counter()-begin
            rows.append(dict(m=m,u=u,key=k,n=n,steps=steps,residual=int(res),seconds=elapsed,**ev(cfg)))
        save(f'duo_dev_{worker}',rows)
        top=sorted([r for r in rows if r['m']==m and r['u']==u],key=lambda z:-z['gain'])[:5]
        print(m,u,round(time.perf_counter()-ts,2),[(v['key'],v['n'],v['steps'],round(v['gain'],6))for v in top],flush=True)
if __name__=='__main__':trial(*map(int,sys.argv[1:]))
