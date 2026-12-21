"""Matched student networks with physics-whitened input. No privileged test variables."""
from crossdyn_plan import *
import crossdyn_analytic as ca
import posterior_net as pn
import posterior_spline as spl
from scipy.special import expit,ndtr
def kind(name):
    return name.split(':',1)[0]
def predict(features,cfg):
    key=str(cfg['key'])
    op=kind(key)
    if features.ndim!=2 or not np.isfinite(features).all():raise ValueError('bad readout input')
    x=np.clip((features-cfg['mean'])/cfg['sd'],-5.,5.)
    for j in range(3):
        x=x@cfg[f'w{j}'].T+cfg[f'b{j}']
        if j<2:x=x*expit(x)
    if op=='exp':x=18.*np.tanh(x/18.)
    if op=='res':x=features[:,:2]*np.array([AMP,-AMP**2/3.])+4.*np.tanh(x/4.)
    if op=='mix':x=2.*np.tanh(x/2.)
    if op=='temp':
        x=features[:,:2]*np.array([AMP,-AMP**2/3.])*np.exp(.75*np.tanh(x))
    if op=='scale':
        x=features[:,:2]*np.array([AMP,-AMP**2/3.])*np.exp(.75*np.tanh(x[:,:2]))+.5*np.tanh(x[:,2:])
    if not np.isfinite(x).all():raise ArithmeticError('Invalid output')
    return x
def fit(data,key,seed,steps=160,width=24,lr=.003,wd=.05,bs=128,batch_mode='replacement'):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    op=kind(key)
    single=lambda x:torch.tensor(np.asarray(x).copy(),dtype=torch.float32)
    feature=data['features']
    mean=feature.mean(0);sd=np.maximum(feature.std(0),.0001)
    inputs=single(np.clip((feature-mean)/sd,-5.,5.))
    base=single(feature[:,:2]*np.array([AMP,-AMP**2/3.]))
    cfg=dict(key=key,width=width,steps=steps,bs=bs,lr=lr,wd=wd,seed=seed,n=len(feature),mean=mean,sd=sd)
    outputs=dict(exp=2,res=2,temp=2,scale=4,mix=2,mdn=9,spline=3*spl.BINS+1,flow=8)
    net=nn.Sequential(nn.Linear(inputs.shape[-1],width),nn.SiLU(),nn.Linear(width,width),
                      nn.SiLU(),nn.Linear(width,outputs[op]))
    if op in ('res','temp','scale','mix'):
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    z,v,x,a,s,idx=pn.prepare(data,steps,bs,seed+1)
    if batch_mode=='permutation':
        if op!='mix':raise ValueError('Epoch sensitivity is only for the residual mixture')
        idx=epoch_indices(len(feature),steps,bs,seed+1)
        cfg['batch_mode']=batch_mode
    elif batch_mode!='replacement':raise ValueError('Unknown batch mode')
    ix=torch.as_tensor(idx.copy())
    method=key.split(':',1)[1] if ':' in key else ''
    if op in ('exp','res','temp','scale','mix'):
        target=ca.target(data,method)
        cfg.update(moment=(target**2).mean(0),peak=abs(target).max())
        target=single(target)
        pts,w=pn.grid(48)
        integrand=single(pn.leg(pts,2).T)
        weights=single(data['base'] if op=='mix' else np.log(w))
    elif op=='flow':
        target=pn.targets(data,z,v,x,a,s,idx,method)
        cfg.update(moment=np.array([(target**2).mean()]),peak=abs(target).max())
        target=single(target)
        phi=single(s[...,None]*pn.terms(x,a))
    elif op=='spline':unit=single(.5*(data['theta']/AMP+1.))
    elif op=='mdn':zval=single(data['z'])
    def pred(i):
        val=net(inputs[i])
        if op=='exp':return 18.*torch.tanh(val/18.)
        if op=='res':return base[i]+4.*torch.tanh(val/4.)
        if op=='mix':return 2.*torch.tanh(val/2.)
        if op=='temp':return base[i]*torch.exp(.75*torch.tanh(val))
        if op=='scale':return base[i]*torch.exp(.75*torch.tanh(val[:,:2]))+.5*torch.tanh(val[:,2:])
        return val
    for j,i in enumerate(ix):
        opt.zero_grad(set_to_none=True)
        out=pred(i)
        if op in ('exp','res','temp','scale','mix'):
            ref=weights[i] if op=='mix' else weights
            loss=(torch.logsumexp(out@integrand+ref,dim=1)-(target[i]*out).sum(-1)).mean()
        elif op=='flow':
            loss=((out*phi[j]).sum(-1)-target[j]).square().mean()
        elif op=='spline':
            loss=-spl.torch_ll(out,unit[i]).mean()
        elif op=='mdn':
            l,b,h=out.chunk(3,dim=-1)
            h=2.5*torch.tanh(h/2.5)
            logp=-.5*((zval[i,None]-b)*torch.exp(-h)).square()-h
            loss=(torch.logsumexp(l,dim=-1)-torch.logsumexp(l+logp,dim=-1)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step();sch.step()
    for j in range(3):
        cfg[f'w{j}']=net[2*j].weight.detach().numpy().copy()
        cfg[f'b{j}']=net[2*j].bias.detach().numpy().copy()
    with torch.no_grad():ref=pred(slice(0,64)).cpu().numpy()
    val=predict(feature[:64],cfg)
    cfg.update(err=abs(val-ref).max()/(1.+abs(ref).max()))
    if not cfg['err']<1.e-5:raise ArithmeticError('Export mismatch')
    return cfg

def epoch_indices(n,steps,bs,seed):
    g=np.random.default_rng(seed)
    size=steps*bs
    return np.concatenate([g.permutation(n) for _ in range((size+n-1)//n)])[:size].reshape(steps,bs)

def pilot_score(d,cfg):
    x=d['features'];z=d['z']
    if cfg is None:
        op='exp';c=x[:,:2]*np.array([AMP,-AMP**2/3.])
    else:
        op=kind(str(cfg['key']))
        c=predict(x,cfg)
    if op=='mdn':gain,pit=pn.gaussian_mixture(c,z)
    elif op=='mix':
        from crossdyn_base import correct
        vals=correct(d['theta'],tuple(d[k] for k in ('base','left','at')),c)
        gain,pit=vals[:,:2].T
    elif op=='spline':gain,pit=spl.numpy(c,ndtr(z))
    elif op=='flow':
        r,l=pn.transfer(z,c,nsteps=24)
        gain=.5*(z*z-r*r)+l;pit=ndtr(r)
    else:gain,pit=pn.quadrature_density('exp2',c,z,AMP,64)
    assert np.isfinite(gain).all() and np.isfinite(pit).all()
    return dict(gain=gain.mean(),cov90=np.mean(abs(pit-.5)<=.45))
def pilot():
    import torch
    torch.set_num_threads(1)
    settings=[('flow:fm',160,N),('flow:fm',320,LARGE),('flow:path/time',160,N),('flow:force/time',160,N),
              ('flow:dynamic/time',160,N),('flow:joint/time',160,N),('flow:joint/prior3',160,N),
              ('mdn',160,N),('spline',160,N)]
    for mode in ('exp','res','temp','scale'):
        settings.extend([(mode,160,N),(mode,160,LARGE),(mode+':joint/prior',160,N),
                         (mode+':joint/weak',160,N),(mode+':joint/fit',160,N),
                         (mode+':joint/fit',60,N),(mode+':joint/fit',320,N)])
    rows=[]
    for law,u in cases(True):
        start=time.perf_counter()
        d=load(path(CACHE,law,u,True))
        result=pilot_score(d['test'],None)
        rows.append(dict(law=law,u=u,key='analytic',n=0,steps=0,**result))
        for key,steps,n in settings:
            cfg=fit(select(d['train'],n),key,int(d['seed'])+5000,steps=steps)
            rows.append(dict(law=law,u=u,key=key,n=n,steps=steps,**pilot_score(d['test'],cfg)))
        save('crossdyn_pilot_b',rows)
        best=sorted(rows[-len(settings)-1:],key=lambda x:-x['gain'])[:4]
        print(law,u,round(time.perf_counter()-start,1),[(b['key'],b['steps'],round(float(b['gain']),6)) for b in best],flush=True)
if __name__=='__main__':pilot()
