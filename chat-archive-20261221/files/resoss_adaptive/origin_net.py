"""Joint neural training and unbiased held-out risk differences for weak coupling."""
from common import *
from period_store import load,dump
import rbnet as rn
import posterior_net as pn
import period_readout as pr
from posterior_gate import AMP
from scipy.special import logsumexp,softmax
def fit(d,key,seed,steps=180,width=24,bs=128,lr=.003,residual=True,scale=True,n=None):
    import torch
    from torch import nn
    if n is None:n=len(d['theta'])
    torch.manual_seed(seed)
    obs={k:v[:n]for k,v in d['y'].items()}
    cfg=dict(**pr.norm(obs),m=int(d['m']),tau=float(d['tau']),amp=AMP,method='exp2',key=key,
             seed=int(seed),n=n,steps=steps,residual=int(residual),width_hidden=width,cap=0.)
    factor=np.clip(np.median(np.sqrt(obs['even'][:,7])),.003,1.)if scale else 1.
    coeff=np.array([factor,factor**2])
    cfg['scale2']=coeff
    s=lambda a:torch.tensor(np.ascontiguousarray(a),dtype=torch.float32)
    h=s(pn.normals(obs,cfg))
    y=s(d['label_'+key][:n,:2])
    z,w=pn.grid(32)
    lp=rn.base(pn.analytic_coeff(obs),np.broadcast_to(z,(n,len(z))))if residual else np.zeros((n,len(z)))
    prior=s(lp+np.log(w))
    poly=s(pn.leg(z,2).T)
    sign=s([-1.,1.])
    shift=s(coeff)
    hidden=nn.Sequential(nn.Linear(h.shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
    if residual:
        nn.init.zeros_(hidden[-1].weight);nn.init.zeros_(hidden[-1].bias)
    opt=torch.optim.AdamW(hidden.parameters(),lr=lr,weight_decay=.05)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    cap=2. if residual else 12.
    cfg['cap']=cap
    def pred(i):
        a=hidden(h[i]);b=.5*(a[:,0]+sign*a[:,1])
        return shift*cap*torch.tanh(b/cap)
    ids=np.random.default_rng(seed+1).integers(n,size=(steps,bs))
    for i in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        a=pred(i)
        loss=(torch.logsumexp(a@poly+prior[i],dim=-1)-(a*y[i]).sum(-1)).mean()/factor**2
        loss.backward()
        nn.utils.clip_grad_norm_(hidden.parameters(),3.)
        opt.step();sch.step()
    for j in range(3):
        cfg[f'w{j}']=hidden[2*j].weight.detach().numpy().copy()
        cfg[f'b{j}']=hidden[2*j].bias.detach().numpy().copy()
    with torch.no_grad():ref=pred(slice(0,64)).numpy()
    val=output({k:v[:64]for k,v in obs.items()},cfg)
    cfg['export']=float(abs(val-ref).max()/(factor+abs(ref).max()))
    assert cfg['export']<2.e-5
    return cfg
def output(x,cfg):
    return pn.output(x,cfg)*cfg['scale2']
def setup(d,nodes=48):
    c=pn.analytic_coeff(d['y'])
    t=d['theta']/AMP
    z,w=pn.grid(nodes)
    p=rn.base(c,np.broadcast_to(z,(len(t),len(z))))
    h=rn.base(c,t[:,None])[:,0]
    return dict(t=t,P=pn.leg(z,2).T,sample=pn.leg(t,2),lw=np.log(w),lp=p,h=h,z=z)
def evaluate(d,b,cfg,ref='origin'):
    # Same working analytic base for the entire residual family.
    direct=cfg is not None and int(cfg['residual'])==0
    theta=d['theta']
    moment=np.zeros((len(theta),2))if cfg is None else output(d['y'],cfg)
    psi=moment@b['P']+b['lw']
    if not direct:psi=psi+b['lp']
    Z=logsumexp(psi,axis=1)
    plain=(moment*b['sample']).sum(1)-Z
    testlabel=(moment*d['label_'+ref]).sum(1)-Z
    # Add the same base contribution only to comparable models.
    if not direct:
        plain=plain+b['h']
        testlabel=testlabel+b['h']
    else:
        # Avoid comparing a direct statistic to a hard-scored analytic
        # constant as if the latter had also been Rao-Blackwellized.
        testlabel=plain.copy()
    mean=AMP*(softmax(psi,axis=1)@b['z'])
    return np.column_stack([plain,testlabel,mean])
def dev(i,m,u):return ROOT/'origin_cache'/f'development_{m}_{i}_{u}.npz'
def run_dev(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    out=[]
    for ix,(i,m,u)in enumerate((i,m,u)for i in (1,0,2,3)for m in (3,1) for u in range(3)):
        if ix%total!=worker or not dev(i,m,u).exists():continue
        d=load(dev(i,m,u));test=load(dev(i,m,-1));b=setup(test)
        ref=evaluate(test,b,None)
        for key in ('origin','joint','fixed','old','oldjoint','oldall','minimum','reduced','sensor','naive',
                    'weak','hard','teacher','oldteacher'):
            for steps,scale in [(180,True),(90,True),(180,False)]:
                if key not in ('origin','hard','reduced') and (steps!=180 or not scale):continue
                cfg=fit(d,key,int(d['seed'])+5000,steps=steps,scale=scale)
                val=evaluate(test,b,cfg)
                basez=ref[:,0].mean()
                change=val-ref
                mean=val[:,2]
                # E[theta|Y] = A E[T1|Y], so a paired squared-error contrast
                # has a second unbiased estimator independent of fitting.
                y0=ref[:,2]
                mse=((mean-y0)*(mean+y0-2.*test['theta'])).mean()
                smooth=((mean-y0)*(mean+y0-2.*AMP*test['label_origin'][:,0])).mean()
                out.append(dict(i=i,m=m,u=u,key=key,steps=steps,scale=int(scale),value=val[:,0].mean(),analytic=basez,
                    diff=change[:,0].mean(),stable=change[:,1].mean(),mse=mse,smoothed=smooth,
                    err=change[:,0].std()/np.sqrt(len(val)),stableerr=change[:,1].std()/np.sqrt(len(val)),
                    second=(d['label_'+key][:,0]**2).mean(),alpha=cfg['scale2'][0]))
        print(i,m,u,'%.5f'%basez,[(z['key'],round(float(z['stable']*1.e4),4))for z in out if
              (z['i'],z['m'],z['u'])==(i,m,u) and z['scale']==1 and z['steps']==180 and z['key']in (
                 'origin','joint','reduced','oldall','old','teacher','hard')],flush=True)
        save(f'origin_net_dev_{worker}',out)
if __name__=='__main__':run_dev(*map(int,sys.argv[1:]))
