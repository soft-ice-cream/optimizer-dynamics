"""Neural exponential-family correction of a resonant working likelihood."""
from common import *
import posterior_net as pn
import period_readout as pr
from period_store import load,dump
from posterior_gate import AMP
from scipy.special import expit,softmax,logsumexp
def dev(m,j):return ROOT/'rb_cache'/f'rbd_{m}_{j}.npz'
def base(curve,z,amp=AMP):
    return pn.energy_curve('analytic',curve,amp*z)
def fit(d,key,seed,degree=2,residual=True,width=24,bs=128,steps=180,scale=2.,lr=.003,wd=.05):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    cfg=dict(**pr.norm(d['y']),m=int(d['m']),amp=float(d['amp']),method=f'exp{degree}',
             degree=degree,key=key,seed=int(seed),width_hidden=width,steps=steps,bs=bs,scale=scale,
             lr=lr,wd=wd,cap=0.,residual=int(residual))
    U=pn.normals(d['y'],cfg)
    B=pn.analytic_coeff(d['y'])
    z,w=pn.grid(32)
    pri=base(B,np.broadcast_to(z,(len(U),len(z))),cfg['amp']) if residual else np.zeros((len(U),len(z)))
    s=lambda a:torch.tensor(a,dtype=torch.float32)
    x=s(U)
    sign=s(pn.parity(cfg['method']))
    prior=s(pri+np.log(w))
    pol=s(pn.leg(z,degree).T)
    target=s(d['label_'+key][:,:degree])
    if not torch.isfinite(target).all():raise ArithmeticError('Nonfinite label')
    model=nn.Sequential(nn.Linear(x.shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,degree))
    if residual:
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    def pred(i):
        y=model(x[i])
        raw=.5*(y[:,0]+y[:,1]*sign)
        return scale*torch.tanh(raw/scale)
    indices=np.random.default_rng(seed+1).integers(len(x),size=(steps,bs))
    for i in torch.as_tensor(indices):
        opt.zero_grad(set_to_none=True)
        a=pred(i)
        loss=(torch.logsumexp(prior[i]+a@pol,dim=-1)-(a*target[i]).sum(-1)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step();sch.step()
    for j in range(3):
        cfg['w'+str(j)]=model[2*j].weight.detach().numpy().copy()
        cfg['b'+str(j)]=model[2*j].bias.detach().numpy().copy()
    cfg['cap']=scale
    with torch.no_grad():ref=pred(slice(0,64)).numpy()
    cand=pn.output({k:v[:64]for k,v in d['y'].items()},cfg)
    cfg['check']=np.max(abs(ref-cand))
    assert cfg['check']<1.e-4
    return cfg
def predict(obs,cfg):
    C=pn.analytic_coeff(obs)
    if cfg is None:return C,np.zeros((len(C),1))
    z=pn.output(obs,cfg)
    if not bool(cfg['residual']):C[:,:4]=0.
    return C,z
def at(z,c,b,amp=AMP):
    return base(c,z,amp)+np.einsum('ni,nki->nk',b,pn.leg(z,b.shape[1]))
def evaluate(test,cfg,nodes=48,details=False):
    c,b=predict(test['y'],cfg)
    amp=float(test['amp'])
    t=test['theta']/amp
    z,w=pn.grid(nodes)
    phi=at(np.broadcast_to(z,(len(t),nodes)),c,b,amp)+np.log(w)
    val=at(t[:,None],c,b,amp)[:,0]-logsumexp(phi,axis=1)
    if not details:return val
    tt=.5*(1.+t[:,None])*(1.+z)-1.
    F=.5*(1.+t)*np.exp(logsumexp(at(tt,c,b,amp)+np.log(w),axis=1)-logsumexp(phi,axis=1))
    mu=amp*(softmax(phi,axis=1)@z)
    if not np.isfinite(F).all() or F.min()<-1.e-5 or F.max()>1.00001:raise ArithmeticError('Bad CDF')
    return np.stack([val,F,mu],1)
def devrun():
    import torch
    torch.set_num_threads(1)
    out=[]
    for m in (3,2,1):
        test=load(dev(m,-1))
        ref=evaluate(test,None).mean()
        for j in (0,1,2,3):
            data=load(dev(m,j))
            for key in ('hard','rb','rbheat','prior','rbprior','local','rblocal','teacher'):
                for k,res,steps,s in [(2,1,180,2.),(2,1,80,2.),(2,0,320,12.),(4,1,180,2.)]:
                    if key not in ('hard','rblocal') and not (k==2 and res and steps==180):continue
                    seed=int(data['seed'])+5000
                    cfg=fit(data,key,seed,k,res,steps=steps,scale=s)
                    value=evaluate(test,cfg).mean()
                    out.append(dict(m=m,j=j,key=key,k=k,res=res,steps=steps,score=value,analytic=ref,
                                  diff=value-ref,check=cfg['check']))
            print(m,j,round(ref,6),[round(float(r['diff']),6)for r in out if r['m']==m and r['j']==j],flush=True)
            save('rbnet_dev',out)
if __name__=='__main__':devrun()
