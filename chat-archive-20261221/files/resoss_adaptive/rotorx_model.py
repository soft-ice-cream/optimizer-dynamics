"""Same nonlinear gate with different physically admissible sets of predictions."""
from rotorx_pre import *
def context(d,k):
    frame={'raw':'raw','canon':'ref','comb':'joint'}.get(k,'ref')
    arm=k if k in ARMS else 'half'
    # Inputs are identical for the shared, spectral and covariance variants.
    # Only the final list of candidate values can change across these arms.
    ctx=np.concatenate([d[frame],d['info']],-1)
    z=np.concatenate([d['p'+frame],d['spec'],d[arm]],-1)
    n=z.shape[-1]
    mask=np.zeros(n,dtype=bool)
    if k in ('raw','canon','comb'):mask[:20]=True
    elif k=='harmonic':mask[:24]=True
    elif k=='dynamic':mask[24:]=True
    elif k=='nospec':
        mask[:20]=True;mask[24:]=True
    elif k in ARMS:mask[:]=True
    else:raise KeyError(k)
    v=np.concatenate([z,np.zeros_like(z[:,:,:1])],axis=-1)
    return ctx,pack(v).astype('f'),np.r_[mask,True]
def weights_file(method,seed,fold='source'):
    return WEIGHT/f'{fold}_{method}_{seed}.npz'
def fit(train,y,w,valid,target,weight,k,seed,steps=24,width=48,lr=.003,batch=256,context_fn=context):
    import torch
    from torch import nn
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    c,a,m=context_fn(train,k);d,b,n=context_fn(valid,k)
    assert np.array_equal(m,n)
    def tensor(x):return torch.tensor(x,dtype=torch.float32)
    U=tensor(c);V=tensor(d);A=tensor(a);B=tensor(b)
    Y=tensor(pack(y));Z=tensor(pack(target))
    W=tensor(w/w.mean());L=tensor(weight/weight.sum())
    active=torch.tensor(m,dtype=torch.bool)
    model=nn.Sequential(nn.Linear(c.shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                        nn.Linear(width,len(m)))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.04*lr)
    best=np.inf;trace=[]
    def loss(X,P,T):
        logits=model(X)
        logits=logits.masked_fill(~active,-100.)
        pred=(P*torch.softmax(logits,dim=-1).unsqueeze(-1)).sum(-2)
        return (pred-T).square().sum(-1).mean(-1)
    for ep in range(steps):
        train_loss=0.
        for idx in torch.randperm(len(U)).split(batch):
            residual=loss(U[idx],A[idx],Y[idx])
            obj=(residual*W[idx]).mean()
            opt.zero_grad(set_to_none=True)
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            train_loss+=obj.detach().item()*len(idx)
        schedule.step()
        with torch.no_grad():
            error=loss(V,B,Z)
            value=torch.dot(error,L).item()
            trace.append([train_loss/len(U),value])
            if np.isfinite(value)and value<best:
                best=value
                result=dict(seed=seed,key=k,epoch=ep+1,valid=value,mask=m,
                        **{name:p.detach().cpu().numpy().copy()for name,p in model.state_dict().items()})
                actual=(B*model(V).masked_fill(~active,-100.).softmax(-1).unsqueeze(-1)).sum(-2)
                validation=actual.detach().cpu().numpy().copy()
    result.update(trace=np.array(trace))
    clone=infer(valid,result,context_fn=context_fn)
    err=abs(clone-convert(validation)).max()
    if err>=8.e-6 or not np.isfinite(result['trace']).all():raise ArithmeticError(err)
    result.update(err=err)
    return result
def infer(d,model,details=False,context_fn=context):
    from scipy.special import softmax,expit
    c,z,m=context_fn(d,str(model['key']))
    if not np.array_equal(m,model['mask']):raise ValueError('Mask mismatch')
    p=c.astype(np.float64)
    for layer in ('0','2','4'):
        p=p@model[layer+'.weight'].T+model[layer+'.bias']
        if layer!='4':p*=expit(p)
    prob=softmax(np.where(m,p,-100.),axis=-1)
    pred=np.sum(prob*convert(z),axis=-1)
    if not np.isfinite(pred).all() or np.max(abs(pred))>1.00001:raise ArithmeticError
    return (pred,prob)if details else pred
def source(seed,names,dev=True):
    tr=data('fit2',True)
    val=data('dev2',True)
    train=load(file('fit2'));valid=load(file('dev2'))
    w=weights(tr['ids'],tr['note'])
    v=weights(val['ids'],val['note'])
    rows=[]
    for name in names:
        t=time.perf_counter()
        dest=weights_file(name,seed,'dev'if dev else'source')
        if dest.exists():m=load(dest)
        else:
            m=fit(train,tr['target'],w,valid,val['target'],v,name,seed)
            m.update(seconds=time.perf_counter()-t)
            archive(dest,m,True)
        line=dict(arm=name,seed=seed,valid=float(m['valid']),epoch=int(m['epoch']),
                  reload=float(m['err']),seconds=float(m['seconds']))
        print(line,flush=True);rows.append(line)
    write(('dev_train_'if dev else'train_')+str(seed),rows)
DEV=('raw','canon','comb','harmonic','edges','half','split','frozen','reverse','nospec','dynamic')
if __name__=='__main__':source(2300000001,DEV)
