"""2 x 2 intervention on the first and next 31 updates. Common ramp after step 32."""
import torch
import train as m
import numpy as np
import json
import math

def schedule(t,j):
    # Bit 0 replaces step 1. Bit 1 replaces steps 2 to 32.
    if (t==0 and j&1) or (1<=t<32 and j&2):
        return .001
    return m.rate(t,1)

@torch.no_grad()
def evaluate(net,x,y):
    net.eval()
    with torch.autocast("cuda",torch.bfloat16):
        z = torch.cat([net(a) for a in x.split(m.B)]).float()
    ce = m.F.cross_entropy(z,y).item()
    acc = (z.argmax(1)==y).float().mean().item()
    net.train()
    return ce,acc,z-z.mean(1,keepdim=True)

def run(seed,j,inputs,reference):
    batch,xval,yval = inputs
    torch.manual_seed(seed)
    model = m.ViT().cuda()
    rng = torch.Generator(device="cuda").manual_seed(10000+seed)
    decay,nodecay = [],[]
    for name,p in model.named_parameters():
        (decay if p.ndim>=2 and name not in ('pos','cls') else nodecay).append(p)
    opt = torch.optim.AdamW([{'params':decay,'weight_decay':.05},
                             {'params':nodecay,'weight_decay':0.}],
                            lr=.001,betas=(.9,.999),fused=True)
    rows = []
    t = 0
    def measure():
        ce,acc,z = evaluate(model,xval,yval)
        if not j:
            reference[t] = z
        rms = float((z-reference[t]).square().mean().sqrt())
        rows.append([t,ce,acc,rms])
    measure()
    for _ in range(3):
        for i in torch.randperm(m.B*m.STEPS,generator=rng,device="cuda").split(m.B):
            x,y = batch(i,rng)
            for g in opt.param_groups:
                g["lr"] = schedule(t,j)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.bfloat16):
                loss = m.F.cross_entropy(model(x),y,label_smoothing=.1)
            loss.backward()
            opt.step()
            t += 1
            if t in (1,32,225,675):
                measure()
    print(json.dumps(dict(seed=seed,arm=j,measurements=rows),allow_nan=False),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = m.data()
    for seed in range(4101,4104):
        reference = {}
        for j in range(4):
            run(seed,j,inputs,reference)
