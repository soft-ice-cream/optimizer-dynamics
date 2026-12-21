"""Graph learning on replayed observations. All models see the same features and labels."""
from common import *
import graphnet as netgraph
from replay_store import CACHE,DEV,prefix
from graphnet import torch,nn,F
from scipy.stats import rankdata
torch.set_num_threads(1)
def loadpath(where):
    with np.load(where,allow_pickle=False) as d:
        return tuple(torch.from_numpy(d[k])for k in ('x','g','target'))
def fit(train,seed,kind='vector',width=24,steps=400,bs=48,lr=.003,drop=.25,wd=.02):
    x,g,t=train
    n=x.shape[1]
    i,j=netgraph._edge_idx(n)
    if t.shape!=(len(x),len(i)) or not torch.all((t==0.) | (t==1.)):
        raise ValueError('Bad labels')
    model=netgraph._make(kind,x.shape[-1],width,drop,seed)
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.04*lr)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed)+1)
        for _ in range(steps):
            ix=torch.from_numpy(rng.integers(len(x),size=bs))
            opt.zero_grad(set_to_none=True)
            logits=model(x[ix],g[ix])[:,i,j]
            loss=F.binary_cross_entropy_with_logits(logits,t[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            schedule.step()
        if not torch.isfinite(loss):raise ArithmeticError('Unstable fit')
    return model.eval()
def export(model,kind,width):
    params={k:w.detach().numpy().copy() for k,w in model.state_dict().items()}
    return dict(kind=kind,width=width,**params)
def predict(model,test):
    x,g,t=test
    i,j=netgraph._edge_idx(x.shape[1])
    if model is None:return (x[:,i,j,6]+x[:,j,i,6]).numpy().astype(float)
    with torch.no_grad():
        out=[model(x[b:b+96],g[b:b+96])[:,i,j].numpy() for b in range(0,len(x),96)]
    return np.concatenate(out).astype(float)
def metrics(y,logit):
    s=logit.ravel()
    p=y.ravel()>0.
    n=p.sum()
    acc=((s>0.)==p).mean()
    auc=(rankdata(s)[p].sum()-n*(n+1)/2)/(n*(len(p)-n))
    loss=np.logaddexp(0.,np.where(p,-s,s)).mean()
    return dict(loss=loss,auc=auc,acc=acc)
def run(i,dev=True,conf=None,keep=None):
    path=CACHE/prefix(i,dev)
    cfg=json.loads((path/'complete.json').read_text(encoding='utf8'))
    n,m,N,K,stress,seed,modes=cfg.values()
    test=loadpath(path/'test.npz')
    target=test[-1].numpy()
    base=dict(i=i,n=n,m=m,N=N,K=K,stress=stress,seed=seed)
    scores={'mmse':predict(None,test)}
    if conf is None:conf=netgraph.VECTOR
    for mode in modes:
        d=loadpath(path/(mode+'.npz'))
        if mode==modes[0]:ref=d[-1]
        if not torch.equal(ref,d[-1]):raise ValueError('Training graph mismatch')
        model=fit(d,seed+20000,**conf)
        scores[mode]=predict(model,test)
        if keep is not None:
            z=export(model,conf['kind'],conf['width'])
            np.savez(keep/('%03d_%s.npz'%(i,mode)),**z)
    return [dict(**base,method=k,**metrics(target,v))for k,v in scores.items()]
if __name__=='__main__':
    out=[]
    for i in range(len(DEV)):
        start=time.perf_counter()
        rows=run(i)
        print(i,'%.2fs'%(time.perf_counter()-start),[(r['method'],round(r['loss'],5),round(r['auc'],4))for r in rows],flush=True)
        out.extend(rows)
        save('replay_learn_dev',out)
