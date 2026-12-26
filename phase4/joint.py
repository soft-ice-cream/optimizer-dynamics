"""Mechanistic cross-adjoint diagnostic. No direct optimizer intervention."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchvision.datasets import CIFAR10

import train as model
from phase1.run import B, N, groups
from phase1.cpu import step, snapshot, restore
from phase2.gate import grads
from phase3.run import Tiny, rate, reverse_step, flat, grad
from phase4.run import digest, circle


def compute(arm, seed, smoke=False, device='cpu'):
    """The second path supplies its *own* frozen terminal gradient and conversely."""
    start=perf_counter()
    if not smoke:
        os.environ.setdefault('CIFAR_HOME','./data')
        if device=='cpu':
            CIFAR10(os.environ['CIFAR_HOME'],train=True,download=True)
        fetch,_,_=model.data()
    torch.manual_seed(seed)
    net=Tiny() if smoke else model.ViT()
    init=digest(flat(net.parameters()))
    net.to(device)
    def batch(ids,g):
        if smoke:
            return torch.randn(B,6,generator=g,device='cpu').to(device),torch.randint(
                10,(B,),generator=g,device='cpu').to(device)
        return tuple(t.to(device) for t in fetch(ids,g))

    opt=(torch.optim.AdamW(groups(net),lr=.001,foreach=False) if arm=='W' else
         torch.optim.RAdam(groups(net),lr=.001,decoupled_weight_decay=True,foreach=False))
    ps=list(net.parameters())
    sizes=[p.numel() for p in ps]
    decay={id(p):group['weight_decay'] for group in opt.param_groups for p in group['params']}
    wd=flat(torch.full_like(p,decay[id(p)]) for p in ps)
    def pieces(v):
        return [u.view_as(p) for p,u in zip(ps,v.split(sizes),strict=True)]

    g=torch.Generator().manual_seed(10000+seed)
    order=torch.randperm(N,generator=g)
    for t,idx in enumerate(order[:33*B].split(B),1):
        if t==33:
            old=flat(p.detach()*(1-rate(t,arm)*decay[id(p)]) for p in ps)
            initial=flat(ps)
        step(net,opt,batch(idx,g),rate(t,arm))
    fixed=snapshot(net,opt)
    theta=flat(ps)
    shift=theta.double()-old.double()
    lens=[0]*14
    for name,p in net.named_parameters():
        label=int(name.split('.')[1])+1 if name.startswith('blocks.') else (
            13 if name.startswith(('head.','norm.')) else 0)
        lens[label]+=p.numel()
    assert min(lens)>0
    w=torch.stack([v.norm() for v in shift.split(lens)]).cpu()
    axes=[v/length for v,length in zip(shift.split(lens),w,strict=True)]
    def project(x):
        return torch.stack([u@v for u,v in zip(axes,x.double().split(lens),strict=True)]).cpu()
    P,alpha,_,r,_=circle(project(flat(p.grad for p in ps)),project(old.double()-initial.double()),w)
    read=lambda x: P@project(x)
    read_mean=sum(project(grad(net,batch(i,g))) for i in order[33*B:50*B].split(B))/17
    b=P@read_mean
    info=dict(seed=seed,arm=arm,backend=device,torch=str(torch.__version__),
              init=init,order=digest(order),state=digest(theta),b=b.tolist(),alpha=alpha,r=r)
    pool=order[50*B:]
    streams,terminals,labels=[],[],[]
    for i in range(2):
        k=10*seed+i
        perm=torch.Generator().manual_seed(10_000_000+k)
        aug=torch.Generator().manual_seed(20_000_000+k)
        idx=pool[torch.randperm(len(pool),generator=perm)[:3400]]
        all_data=[batch(x,aug) for x in idx.split(B)]
        streams.append(all_data[:15])
        labels.append(digest(idx))
        restore(net,opt,fixed)
        for p in ps:
            opt.state[p]['step'].fill_(33)
        for t,xy in enumerate(streams[-1],34):
            step(net,opt,xy,rate(t,arm))
        terminals.append(sum(grad(net,xy) for xy in all_data[15:])*.5)
        print(arm,seed,'terminal',i,round(perf_counter()-start,2),flush=True)
    # Re-run each path for its own tape to keep memory small. Neither p changes.
    info.update(ids=labels,terminal=[digest(t) for t in terminals],
                e=[read(t).tolist() for t in terminals])
    results=[]
    residual=0.
    for i,stream in enumerate(streams):
        restore(net,opt,fixed)
        for p in ps:
            opt.state[p]['step'].fill_(33)
        tape=[]
        for t,xy in enumerate(stream,34):
            before=flat(ps)
            step(net,opt,xy,rate(t,arm))
            tape.append((t,before,flat(opt.state[p]['exp_avg'] for p in ps),
                         flat(opt.state[p]['exp_avg_sq'] for p in ps),flat(p.grad for p in ps)))
        # For path i use both terminal cotangents p_1,p_2, with a shared gradient graph.
        adj=[(p,torch.zeros_like(p),torch.zeros_like(p)) for p in terminals]
        for t,before,m,v,gt in reversed(tape):
            with torch.no_grad():
                for p,z in zip(ps,pieces(before),strict=True):
                    p.copy_(z)
            back=[reverse_step(t,arm,wd,m,v,gt,j,False) for j in adj]
            replay,hv=grads(net,stream[t-34],{j:pieces(u[3]) for j,u in enumerate(back)})
            residual=max(residual,float((flat(replay)-gt).norm()/gt.norm().clamp_min(1e-20)))
            adj=[(x[0]+flat(hv[j]),x[1],x[2]) for j,x in enumerate(back)]
        results.append([read(z[0]).tolist() for z in adj])
        print(arm,seed,'pullback',i,round(perf_counter()-start,2),flush=True)
        del tape
    assert residual<1e-4
    info.update(pull=results,replay=residual,total=perf_counter()-start)
    return info


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=['W','R'],required=True)
    ap.add_argument('--seed',type=int,choices=range(6801,6805),required=True)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(2 if args.smoke else min(4,os.cpu_count() or 2))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model.DEVICE='cpu'
    with sdpa_kernel(SDPBackend.MATH):
        out=compute(args.arm,args.seed,args.smoke,args.device)
    if args.smoke:
        from phase4.run import run
        with sdpa_kernel(SDPBackend.MATH):
            ref=run(args.seed,args.arm,True,args.device)
        for i in range(2):
            for l,r in [(ref['b'],out['b']), (ref['draws'][i]['e'],out['e'][i]),
                        (ref['draws'][i]['q'],out['pull'][i][i])]:
                assert max(abs(x-y) for x,y in zip(l,r,strict=True))<1.e-10
        print('crossed tape diagonal matched')
    else:
        with Path(f'joint-{args.arm}-{args.seed}.json').open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(out,allow_nan=False)+'\n')
