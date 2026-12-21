"""Odd conditional logit correction. Optional nonlinear calibration, paired SGD and ridge."""
from ends_fit import *
from ends_features import extract
from period_store import load,dump
def context(x,base):
    ans=dict(x)
    if base!='mixed':
        s=x[base];b=x['mixed']
        ans['mixed']=s
        # Differences of cheap approximations carry information about model bias.
        ans['odd']=np.column_stack([x['odd'],s,s-b])

        # Use only per-example quantities in deployment.
        ans['even']=np.column_stack([x['even'],np.log1p(s**2),np.log1p((s-b)**2),np.sign(s*b)])
    return ans
def arrays(tr,k,n):
    if k in ('pair','pair_hard','pair_half','single'):
        sel=slice(n)
        xp,xa=subset(tr['xp'],sel),subset(tr['xa'],sel)
        mass=tr['mass'][sel]
        if k=='single':
            mask=tr['s'][sel]>0.
            return unique(xp,xa,mask),mass,mass*np.where(mask,tr['Tp'][sel],tr['Ta'][sel]),False
        p=2.*mass*tr['w'][sel]
        a=2.*mass*(tr['wneg'][sel] if 'wneg'in tr else 1.-tr['w'][sel])
        frac={'pair':1.,'pair_half':.5,'pair_hard':0.}[k]
        return (stack(xp,xa),np.r_[p,a],np.r_[p*(frac*tr['Tp'][sel]+1.-frac),
                                           a*(frac*tr['Ta'][sel]-1.+frac)],True)
    return (*supervision(tr,k,n),k.startswith('crn'))
def neural(x,M,T,b,seed,steps=128,bs=128,width=12,lr=.0015,wd=.2,skip=True,paired=False,
           aug=0,two=True,penalty=0.):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    c=plan(x,b,skip)
    c.update(aug=int(aug),seed=seed,steps=steps,width_hidden=width,lr=lr,
             decay=wd,minibatch=bs,penalty=penalty,paired=int(paired))
    a,e,g=design(x,c,aug)
    w=float(c['weight'])
    # Scale the loss once, using only the fitting fold.
    f=lambda v:torch.tensor(np.ascontiguousarray(v),dtype=torch.float32)
    A,E,G,V,D=map(f,(a,e,g,M,T/w))
    body=[nn.Linear(E.shape[1],width),nn.SiLU()]
    if two:body+=[nn.Linear(width,width),nn.SiLU()]
    model=nn.Sequential(*body,nn.Linear(width,A.shape[1]))
    nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    n=len(T)//(1+int(paired))
    if len(T)!=n*(1+int(paired)):raise ArithmeticError('incomplete pairs')
    ids=np.random.default_rng(seed+1).integers(n,size=(steps,bs//(1+int(paired))))
    if paired:ids=np.column_stack([ids,ids+n])
    def output(q):
        delta=(model(E[q])*A[q]).sum(1)
        return G[q]+delta,delta
    for q in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        pr,delta=output(q)
        # BCE up to a common additive constant. Softplus on abs logits
        # has a defined zero derivative at the origin.
        score=(w*pr).abs()
        loss=(V[q]*(score+nn.functional.softplus(-2.*score))/w**2-D[q]*pr+.5*penalty*delta*delta).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step();sch.step()
    keys=['i','h','o']if two else['i','o']
    for l,k in enumerate(keys):
        c['w'+k]=model[2*l].weight.detach().numpy().T.copy()
        c['b'+k]=model[2*l].bias.detach().numpy().copy()
    with torch.no_grad():r=output(slice(0,256))[0].numpy()*w
    raw=predict(subset(x,slice(0,256)),c)
    err=np.max(abs(raw-r)/(1.+abs(raw)))
    assert np.isfinite(err)and err<1.e-5,err
    c.update(export=err,seen=len(np.unique(ids))//(1+int(paired)))
    return c

def train(tr,key,n,b,seed,base='mixed',kind='mlp',**kw):
    x,M,T,paired=arrays(tr,key,n)
    assert len(M)==len(T)==len(x['mixed'])==n*(1+int(paired))
    x=context(x,base)
    if kind=='ridge':c=fit(x,M,T,b,**kw)
    elif kind=='mlp':c=neural(x,M,T,b,seed,paired=paired,**kw)
    else:raise KeyError(kind)
    c.update(base=base,kind=kind,method=key,n=n)
    return c
def apply(x,c):
    return predict(context(x,str(c['base'])),c)
def read_pair(i,j):
    d=load(ROOT/'ends_cache'/f'dev_{i}_{j}.npz')
    z=load(ROOT/'ends_cache'/f'neural_{i}_{j}.npz')
    for k,v in z.items():
        if k in d and isinstance(v,dict):d[k].update(v)
        else:d[k]=v
    return d
def dev(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    rows=[]
    cases=[(12,3,.03),(12,3,.1),(12,3,.36),(12,3,1.),(48,3,.1),(48,3,1.),
              (12,1,.03),(12,1,.36),(48,1,.1),(48,1,1.)]
    for i,(K,m,la)in enumerate(cases):
        b=la/np.sqrt(K);norm=(AMP*b)**2
        if not (ROOT/'ends_cache'/f'neural_{i}_3.npz').exists():continue
        test=read_pair(i,4)
        xp,xa=test['p'],test['a']
        def record(key,j,base,algo,p,a):
            rows.append(dict(i=i,j=j,K=K,m=m,la=la,key=key,base=base,algo=algo,**score(p,a,test,norm)))
        for base in ('mixed','cheap','expert'):
            record('none',-1,base,'skip',xp[base]*AMP*b,xa[base]*AMP*b)
        for j in range(4):
            if j%total!=worker:continue
            tr=read_pair(i,j)
            start=time.perf_counter()
            for base in ('mixed','cheap','expert'):
                for k in ('pair','crn','origin','crn_sensorRB','rb','hard','single','full'):
                    for alg,cfg in [
                         ('rho',dict(kind='ridge',ridge=.05)),
                         ('net',dict()),
                         ('reg',dict(steps=80,lr=.001,penalty=.3)),
                         ('expert',dict(steps=64,lr=.0006,penalty=.2,width=8)),
                         ('deep',dict(steps=224,lr=.002,width=20))]:
                        if k not in ('pair','crn') and alg not in ('net','rho'):continue
                        if base=='expert'and k not in ('pair','crn','full'):continue
                        c=train(tr,k,2048,b,2117300000+i*10000+j*100,base,**cfg)
                        record(k,j,base,alg,apply(xp,c),apply(xa,c))
            print(i,j,round(time.perf_counter()-start,2),flush=True)
        save(f'ends_neural_dev_{worker}',rows)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
