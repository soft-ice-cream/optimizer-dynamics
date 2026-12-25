"""Independent real-CIFAR state-cross check, FP32 CPU. Run python -Bm phase1.cpu."""
import os
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
import train as m
from .run import B, N, STATES, groups, lr, loss_split, mix

SEED=6101

def snapshot(net,opt):
    ps=list(net.parameters())
    return ([p.detach().clone() for p in ps],
            [opt.state[p]['exp_avg'].clone() for p in ps],
            [opt.state[p]['exp_avg_sq'].clone() for p in ps])

@torch.no_grad()
def restore(net,opt,s):
    for p,x,a,b in zip(net.parameters(),*s,strict=True):
        p.copy_(x)
        state=opt.state[p]
        state['step'].fill_(32)
        state['exp_avg'].copy_(a)
        state['exp_avg_sq'].copy_(b)

def step(net,opt,xy,rate):
    for group in opt.param_groups:
        group['lr']=rate
    opt.zero_grad(set_to_none=True)
    for x,y in zip(xy[0].split(25),xy[1].split(25),strict=True):
        loss=F.cross_entropy(net(x),y,label_smoothing=.1)
        (loss*(len(x)/B)).backward()
    opt.step()

@torch.no_grad()
def logits(net,x):
    z=torch.cat([net(a) for a in x.split(25)])
    return z-z.mean(1,keepdim=True)

def main():
    torch.set_num_threads(min(os.cpu_count() or 2,4))
    torch.use_deterministic_algorithms(True)
    m.DEVICE='cpu'
    os.environ.setdefault('CIFAR_HOME','./data')
    CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
    batch,_,_=m.data()
    prefixes={}
    for label in 'WP':
        torch.manual_seed(SEED)
        net=m.ViT()
        opt=torch.optim.AdamW(groups(net),lr=.001,betas=(.9,.999),foreach=False)
        rng=torch.Generator().manual_seed(10000+SEED)
        order=torch.randperm(N,generator=rng)
        for t,i in enumerate(order[:32*B].split(B)):
            step(net,opt,batch(i,rng),lr(t,label*3))
        prefixes[label]=snapshot(net,opt)
        print('prefix',label,'complete',flush=True)
    # New CPU diagnostic, distinct from 8-step forecasts on GPU. The probe uses
    # already visited training examples. Each next batch draws from the remaining pool.
    r=torch.Generator().manual_seed(700000+SEED)
    x,y=batch(order[:B],r)
    pool=order[32*B:]
    assert len(pool)==38600
    trials=[batch(pool[torch.randperm(len(pool),generator=r)[:B]],r) for _ in range(4)]
    result={}
    zbase={}
    for arm in STATES:
        state=mix(prefixes,arm)
        restore(net,opt,state)
        z0=logits(net,x)
        if arm[0] in zbase:
            torch.testing.assert_close(zbase[arm[0]],z0,rtol=0,atol=0)
        zbase[arm[0]]=z0
        outs=[]
        for xy in trials:
            restore(net,opt,state)
            step(net,opt,xy,lr(32,'WWW'))
            outs.append(logits(net,x))
        res=loss_split(torch.stack(outs),z0,y)
        assert res['D']>=-1e-12 and all(torch.isfinite(torch.tensor(list(res.values()))))
        result[arm]=res
        print(arm,res,flush=True)
    assert len(result)==8
    Path('cpu-check.json').write_text(json.dumps(dict(seed=SEED,arms=result),allow_nan=False,indent=2)+'\n')
    print('Same-theta equality passed. Conditional one-step CE split and KL passed.')

if __name__=='__main__':
    main()
