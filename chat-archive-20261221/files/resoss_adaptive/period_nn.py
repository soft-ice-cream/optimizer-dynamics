"""A joint two-head network, shared between signed and symmetric weak interactions."""
from period_core import *
import period_readout as pr
def scale(m):
    return np.array([[1.5,3.4],[1.8,5.5],[2.1,8.]])[m-1]
def context(data,key,m):
    if key=='average':return data['avg'],data['bar']
    if key in ('coarse','coarse_shift'):return data['cheap'],data[key]
    if key in ('shift','local','fast','smooth'):return data['y'],data[key]
    if key=='global':
        a=data['values'][:,5,:].copy()
        a[:,0]=data['global1']
        if 'global2'in data:a[:,1]=data['global2']
        return data['y'],a
    if key in NAMES:return data['y'],data['values'][:,NAMES.index(key)]
    if key in ('paired','paired_third','independent'):return data['y'],None
    raise ValueError(key)
def fit(data,m,key,seed,width=32,steps=320,bs=128,lr=.003,correction=0.,theta=.25,wd=.05,device='cpu',
        fair=False,objective='regression'):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,t=context(data,key,m)
    n=len(x['odd']);s=scale(m)
    count=len(x['odd'])//3 if key in ('paired_third','independent') else n
    start=2*count if key=='independent' else 0
    normalizer={k:v[start:start+count] for k,v in x.items()} if fair else x
    if objective not in ('regression','information','cross_entropy'):raise ValueError(objective)
    if objective=='information' and t is None:raise ValueError('Information head requires derivative labels')
    if objective=='cross_entropy' and t is not None:raise ValueError('Three-way CE requires nonzero alternatives')
    cfg=dict(**pr.norm(normalizer),scale=s,m=m,correction=correction,steps=steps,key=key,seed=seed,
             width_hidden=width,device=str(device),objective=objective,theta=theta,fair=int(fair),
             count=count,lr=lr,bs=bs,wd=wd)
    def single(z):return torch.as_tensor(np.array(z),device=device,dtype=torch.float32)
    def tensor(v):
        o,e=pr.transform(v,cfg)
        return single(np.stack([np.column_stack([o,e]),np.column_stack([-o,e])],axis=1)),single(v['analytic']/s)
    h=tensor(x)
    model=nn.Sequential(nn.Linear(h[0].shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.05)
    def output(z,i):
        a=model(z[0][i])
        b=torch.stack([a[:,0,0]-a[:,1,0],a[:,0,1]+a[:,1,1]],1)*.5
        if correction:b=b+correction*z[1][i]
        return b
    factor=float(s[0]*s[0]/s[1])
    if t is not None:
        target=single(t/s)
    else:
        p=tensor(data['p']);q=tensor(data['n'])
    if t is None and key=='independent':
        shift1=count;shift2=count*2
    else:shift1=shift2=0
    ids=torch.as_tensor(rng.integers(count,size=(steps,bs)),device=device)
    for j,i in enumerate(ids):
        opt.zero_grad(set_to_none=True)
        a=output(h,i+shift2)
        if objective=='information':
            # Estimate the score and observed information. Additive
            # correction to head 2 starts from the working information.
            anchor=correction*h[1][i]
            info=anchor[:,0]**2*factor-a[:,1]
            u=a[:,0].detach()
            truth=(2*u*target[i,0]-u*u)*factor-target[i,1]
            loss=.5*((a[:,0]-target[i,0]).square()+(info-truth).square()).mean()
        elif t is not None:
            loss=(a-target[i]).square().mean()
        elif objective=='cross_entropy':
            b=output(p,i);c=output(q,i+shift1)
            out=torch.cat((a,b,c),0)
            u=out[:,0]*(theta*s[0]);r=out[:,1]*(.5*theta**2*s[1])
            r=r-(torch.logaddexp(u,-u)-np.log(2.))
            target_id=torch.arange(3,device=device).repeat_interleave(len(i))
            loss=nn.functional.cross_entropy(torch.stack((torch.zeros_like(u),r+u,r-u),1),target_id)
        else:
            b=output(p,i);c=output(q,i+shift1)
            # Symmetric contrast. A small positive weight on alternative
            # energies keeps the finite-sample objective bounded.
            D1=(b[:,0]-c[:,0])/(2*theta*s[0])
            D2=(b[:,1]+c[:,1]-2*a[:,1])/(theta**2*s[1])
            energy=.75*a.square()+.125*(b.square()+c.square())
            loss=energy.mean()-(D1+D2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step();sch.step()
        if str(device).startswith('cuda') and j%128==127:
            from gpu_pacing import cadence
            cadence(device)
    for j in range(3):
        cfg['w'+str(j)]=model[2*j].weight.detach().cpu().numpy().copy()
        cfg['b'+str(j)]=model[2*j].bias.detach().cpu().numpy().copy()
    sample={k:v[:96] for k,v in x.items()}
    estimate=predict(sample,cfg)
    with torch.no_grad():
        ref=output(h,slice(0,96)).cpu().numpy()*s
        if objective=='information':
            ref[:,1]+=ref[:,0]**2-(correction*x['analytic'][:96,0])**2
    cfg['check']=np.max(abs(ref-estimate))/(1.+np.max(abs(ref)))
    assert float(cfg['check'])<5.e-5
    return cfg
def predict(x,cfg):
    anchor=float(cfg['correction'])*x['analytic']
    value=pr.neural(x,cfg)+anchor
    if str(cfg.get('objective','regression'))=='information':
        value[:,1]+=value[:,0]**2-anchor[:,0]**2
    return value
def study():
    import period_dev as pd
    import period_store as store
    import torch
    torch.set_num_threads(1)
    rows=[]
    for m in (3,2,1):
        s=1421000000+m*100000
        test=store.load(store.devfile(m,'test'))
        for u in range(3):
            train=store.load(store.devfile(m,u))
            for a in (0.,1.):
                for key in ['path','hybrid','global','bridge','average','paired','paired_third','independent']:
                    t=time.perf_counter()
                    cfg=fit(train,m,key,s+1000*u+500,correction=a)
                    seconds=time.perf_counter()-t
                    x=[predict(test[r],cfg)for r in ('p','y','n')]
                    v=pd.assess([z[:,0] for z in x]);w=pd.assess([z[:,1] for z in x])
                    rows.append(dict(m=m,u=u,correction=a,label=key,seconds=seconds,
                                  signed=v['d1']*.25,mixed=w['shift'],error=cfg['check']))
                save('period_network_development',rows)
                print(m,u,a,[(q['label'],round(float(q['signed']),3),round(float(q['mixed']),3))for q in rows[-8:]],flush=True)
if __name__=='__main__':study()
