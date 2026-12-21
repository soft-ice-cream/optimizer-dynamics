"""Separate finite-step loss curvature from the nonlinear change of the logits.
This is a post-hoc cross-device check on the CPU probe seeds, not new seeds.
"""
import json
import torch
import numpy as np
import probe as p
from train import ViT

def test(seed, batches, device):
    torch.manual_seed(seed)
    net=ViT().to(device).eval()
    train,probe=((x.to(device),y.to(device)) for x,y in batches(seed))
    p.measure(net,train)
    v0=[a.detach().clone() for a in net.parameters()]
    u=[]
    for name,a in net.named_parameters():
        decay=.05 if a.ndim>=2 and name not in ('pos','cls') else 0.
        u.append(-a.grad/(a.grad.abs()+1e-8)-decay*a.detach())
    _,z=p.measure(net,probe)
    slope=sum(float((a.grad*b).double().sum()) for a,b in zip(net.parameters(),u))
    logp=z.double().log_softmax(1)
    prob=logp.exp()
    target=.9*torch.nn.functional.one_hot(probe[1],10).double()+.01
    def inner(a,b):
        return float((a*b).sum(1).mean())
    values=[]
    for eta in (.001/225,.001):
        with torch.no_grad():
            for a,b,d in zip(net.parameters(),v0,u):
                a.copy_(b).add_(d,alpha=eta)
        _,y=p.measure(net,probe,False)
        logq=y.double().log_softmax(1)
        delta=inner(target,logp-logq)
        kl=inner(prob,logp-logq)
        nonlin=inner(prob-target,y.double()-z.double())-eta*slope
        assert abs(delta-eta*slope-kl-nonlin)<1e-9
        values.append([delta,eta*slope,kl,nonlin])
    return values

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    batches=p.inputs()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(json.dumps([test(seed,batches,device) for seed in range(3101,3107)],allow_nan=False))
