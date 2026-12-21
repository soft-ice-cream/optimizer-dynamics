"""Prospective CPU first-step paired probe on real data. No optimizer tuning."""
import json
import math
import os
import numpy as np
import torch
from torchvision.datasets import CIFAR10
import train as m

def inputs():
    data = CIFAR10(os.environ.get("CIFAR_HOME","./data"),train=True,download=True)
    y = np.array(data.targets)
    rng = np.random.default_rng(735904)
    tr = np.stack([rng.permutation(np.where(y==i)[0]) for i in range(10)])[:,:4500].ravel()
    mu = torch.tensor([.4914,.4822,.4465])[None,:,None,None]
    sd = torch.tensor([.247,.243,.261])[None,:,None,None]
    def batches(seed):
        rng = np.random.default_rng(10000+seed)
        a,b = rng.permutation(tr)[:400].reshape(2,200)
        assert not np.intersect1d(a,b).size
        for ids in (a,b):
            x = torch.from_numpy(data.data[ids]).permute(0,3,1,2)
            x = m.F.pad(x,(4,4,4,4),mode='reflect').unfold(2,32,1).unfold(3,32,1)
            dy,dx = rng.integers(9,size=(2,len(x)))
            z = x[np.arange(len(x)),:,dy,dx]
            z = torch.where(torch.from_numpy(rng.random((len(x),1,1,1))<.5),z.flip(-1),z)
            yield ((z.float()/255-mu)/sd).contiguous(),torch.from_numpy(y[ids])
    return batches

def measure(net,batch,grad=True):
    net.zero_grad(set_to_none=True)
    x,y = batch
    out,ce = [],0.
    with torch.set_grad_enabled(grad):
        for xb,yb in zip(x.split(25),y.split(25)):
            z = net(xb)
            loss = m.F.cross_entropy(z,yb,label_smoothing=.1,reduction="sum")/len(x)
            out.append(z.detach())
            ce += loss.item()
            if grad:
                loss.backward()
    return ce,torch.cat(out)

def probe(seed,batches):
    torch.manual_seed(seed)
    net = m.ViT().eval()
    train,other = batches(seed)
    measure(net,train)
    p0 = [p.detach().clone() for p in net.parameters()]
    u = []
    for name,p in net.named_parameters():
        wd = .05 if p.ndim>=2 and name not in ('pos','cls') else 0.
        u.append(-p.grad/(p.grad.abs()+1.e-8)-wd*p.detach())
    before,z = measure(net,other)
    slope = sum(float((p.grad*x).double().sum()) for p,x in zip(net.parameters(),u))
    results = []
    for lr in (.001/225,.001):
        with torch.no_grad():
            for p,v,d in zip(net.parameters(),p0,u):
                p.copy_(v).add_(d,alpha=lr)
        after,y = measure(net,other,False)
        dy = y-z
        rms = (dy-dy.mean(1,keepdim=True)).square().mean().sqrt().item()
        results.append([after-before,lr*slope,after-before-lr*slope,rms])
    return np.array(results)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    batches = inputs()
    report = []
    for seed in range(3101,3107):
        row = probe(seed,batches)
        print(seed,row.tolist(),flush=True)
        report.append(row)
    a = np.array(report)
    assert np.isfinite(a).all()
    header = ["seed","rate","delta_ce","linear","remainder","centered_logit_rms"]
    lines = ["| "+" | ".join(header)+" |","|"+"---|"*len(header)]
    for i,r in enumerate(a):
        for name,v in zip(("warm","peak"),r):
            lines.append("| "+str(3101+i)+" | "+name+" | "+" | ".join(f"{x:.7f}" for x in v)+" |")
    lines.append("Peak minus warm mean loss change = "+str((a[:,1,0]-a[:,0,0]).mean()))
    lines.append("Seeds with positive peak minus warm = "+str(int((a[:,1,0]>a[:,0,0]).sum())))
    print("\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf8') as f:
            print("\n".join(lines),file=f)
    with open("probe.json","w",encoding="utf8") as f:
        json.dump(a.tolist(),f,allow_nan=False)
