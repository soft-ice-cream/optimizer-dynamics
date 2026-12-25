"""Exploratory, independent finite-amplitude input/output check on CPU."""
import os
from pathlib import Path
import json
import math
import torch
from torchvision.datasets import CIFAR10
import train as m
from .run import B,N,groups,lr,loss_split
from .cpu import restore,snapshot,step,logits

def experiment(seed,batch):
    states={}
    for k in 'WP':
        torch.manual_seed(seed)
        net=m.ViT()
        opt=torch.optim.AdamW(groups(net),lr=.001,betas=(.9,.999),foreach=False)
        stream=torch.Generator().manual_seed(seed+10000)
        order=torch.randperm(N,generator=stream)
        for t,ids in enumerate(order[:32*B].split(B)):
            step(net,opt,batch(ids,stream),lr(t,k*3))
        states[k]=snapshot(net,opt)
    # One fixed training probe and independent draws from the remaining part of epoch 1.
    g=torch.Generator().manual_seed(seed+810000)
    x,y=batch(order[:B],g)
    pool=order[32*B:]
    samples=[batch(pool[torch.randperm(len(pool),generator=g)[:B]],g) for _ in range(8)]
    z0={}
    for r in 'WP':
        restore(net,opt,states[r])
        z0[r]=logits(net,x)
    result={}
    for donor in 'WP':
        z={(r,h):[] for r in 'WP' for h in [1.,.25]}
        energy=0.
        meanstep=[torch.zeros_like(w) for w in states[donor][0]]
        for trial,xy in enumerate(samples):
            restore(net,opt,states[donor])
            step(net,opt,xy,lr(32,'WWW'))
            reference=logits(net,x)
            with torch.no_grad():
                u=[q-p for q,p in zip(net.parameters(),states[donor][0],strict=True)]
                energy+=sum(a.double().square().sum().item() for a in u)/len(samples)
                for w,a in zip(meanstep,u,strict=True):
                    w.add_(a,alpha=1./len(samples))
                for r,h in z:
                    for q,p,a in zip(net.parameters(),states[r][0],u,strict=True):
                        q.copy_(p).add_(a,alpha=h)
                    out=logits(net,x)
                    z[r,h].append(out)
                    if h==1 and r==donor:
                        torch.testing.assert_close(out,reference,atol=1e-4,rtol=1e-4)
        inputvar=energy-sum(a.double().square().sum().item() for a in meanstep)
        assert inputvar>0
        for (r,h),vs in z.items():
            stack=torch.stack(vs)
            metrics=loss_split(stack,z0[r],y)
            var=stack.double().var(0,correction=0).mean().item()
            assert var>0
            result[r+donor+'_'+str(h)]=dict(**metrics,V=var,input_var=inputvar*h*h,gain=var/(inputvar*h*h))
    for h in [1.,.25]:
        row=lambda k:result[k+'_'+str(h)]['V']
        r1=row('PW')/row('WW')
        r2=row('PP')/row('WP')
        R=math.sqrt(r1*r2)
        Q=math.sqrt((row('WP')/row('WW'))*(row('PP')/row('PW')))
        assert abs(math.log(R*Q*row('WW')/row('PP')))<1e-10
        print(seed,h,'receiver ratios',r1,r2,'R',R,'Q',Q,flush=True)
    return result

if __name__=='__main__':
    torch.set_num_threads(min(os.cpu_count() or 2,4))
    torch.use_deterministic_algorithms(True)
    m.DEVICE='cpu'
    os.environ.setdefault('CIFAR_HOME','./data')
    CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
    batch,_,_=m.data()
    rows={s:experiment(s,batch) for s in (6201,6202,6203)}
    Path('response.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
