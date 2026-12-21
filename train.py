"""Run the paired screen with an existing CIFAR-10 directory. Emit JSONL to stdout."""
import os
import time
import math
import json
import base64
import zlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

D, B, STEPS = 192, 200, 225
SEEDS = (2101, 2102, 2103)
ARMS = ((.9, 1), (.95, 0), (.9, 0), (.95, 1))
DEVICE = 'cuda'

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,3*D)
        self.proj = nn.Linear(D,D)
        self.ff = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,4*D),nn.GELU(),nn.Linear(4*D,D))

    def forward(self,x):
        b,n,d = x.shape
        q,k,v = self.qkv(self.norm(x)).view(b,n,3,3,64).permute(2,0,3,1,4).unbind(0)
        att = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d)
        x = x+self.proj(att)
        return x+self.ff(x)

class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3,D,4,4)
        self.cls = nn.Parameter(torch.randn(1,1,D)*.02)
        self.pos = nn.Parameter(torch.randn(1,65,D)*.02)
        self.blocks = nn.Sequential(*(Block() for _ in range(12)))
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D,10)

    def forward(self,x):
        z = self.patch(x).flatten(2).transpose(1,2)
        z = torch.cat((self.cls.expand(len(x),-1,-1),z),dim=1)+self.pos
        return self.head(self.norm(self.blocks(z)[:,0]))

def data():
    ds = CIFAR10(os.environ['CIFAR_HOME'],train=True,download=False)
    y = np.array(ds.targets)
    rng = np.random.default_rng(735904)
    a = np.stack([rng.permutation(np.where(y==i)[0]) for i in range(10)])
    tr,va = a[:,:4500].ravel(),a[:,4500:].ravel()
    assert len(np.unique(np.r_[tr,va])) == 50000 and len(tr)==B*STEPS
    def xy(ids):
        x = torch.as_tensor(ds.data[ids],device=DEVICE).permute(0,3,1,2).contiguous()
        return x,torch.as_tensor(y[ids],device=DEVICE)
    x,ytr = xy(tr)
    vx,vy = xy(va)
    mu = torch.tensor([.4914,.4822,.4465],device=DEVICE)[None,:,None,None]
    sd = torch.tensor([.247,.243,.261],device=DEVICE)[None,:,None,None]
    def normalize(t):
        return ((t.float()/255-mu)/sd).contiguous(memory_format=torch.channels_last)
    padded = F.pad(x,(4,4,4,4),mode='reflect').unfold(2,32,1).unfold(3,32,1)
    def batch(i,rng):
        top,left = torch.randint(9,(2,B),device=DEVICE,generator=rng)
        flip = torch.rand(B,1,1,1,device=DEVICE,generator=rng)<.5
        crop = padded[i,:,top,left]
        return normalize(torch.where(flip,crop.flip(-1),crop)),ytr[i]
    return batch,normalize(vx),vy

@torch.no_grad()
def read_state(opt,w,t,beta):
    g = w.grad.flatten()
    if t==0:
        return g.norm(),g.new_zeros(()),g.new_zeros(())
    s = opt.state[w]
    m = s['exp_avg']/(1-beta**t)
    v = s['exp_avg_sq']/(1-.999**t)
    u = (m/(v.sqrt()+1e-8)).flatten()
    return g.norm(), (g@u)/(g.norm()*u.norm()).clamp_min(1e-20),u.norm()/math.sqrt(u.numel())

def rate(t,warm):
    if t<STEPS:
        return .001*((t+1)/STEPS if warm else 1.)
    return .0005*(1+math.cos(math.pi*(t-STEPS)/(29*STEPS)))

def run(seed,beta,warm,batch,vx,vy):
    torch.manual_seed(seed)
    model = ViT().to(DEVICE)
    rng = torch.Generator(device=DEVICE).manual_seed(10000+seed)
    decay,nodecay = [],[]
    for name,p in model.named_parameters():
        (decay if p.ndim>=2 and name not in ('pos','cls') else nodecay).append(p)
    opt = torch.optim.AdamW([{'params':decay,'weight_decay':.05},
                             {'params':nodecay,'weight_decay':0.}],
                            lr=.001,betas=(beta,.999),fused=True)
    measurements, val = [], []
    start = time.monotonic()
    for e in range(3):
        model.train()
        for i in torch.randperm(B*STEPS,generator=rng,device=DEVICE).split(B):
            t = len(measurements)
            x,y = batch(i,rng)
            for group in opt.param_groups:
                group['lr'] = rate(t,warm)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                loss = F.cross_entropy(model(x),y,label_smoothing=.1)
            loss.backward()
            measurements.append(torch.stack((loss.detach(),*read_state(opt,model.patch.weight,t,beta),
                                              *read_state(opt,model.head.weight,t,beta))))
            opt.step()
        model.eval()
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
            z = torch.cat([model(x) for x in vx.split(B)]).float()
            ce = F.cross_entropy(z,vy).item()
            acc = (z.argmax(1)==vy).float().mean().item()
        print('#',seed,beta,warm,e+1,round(ce,6),round(acc,5),round(time.monotonic()-start,2),flush=True)
        if not math.isfinite(ce):
            break
        val.append([ce,acc])
    a = torch.stack(measurements).cpu().numpy().astype('<f4')
    print(json.dumps(dict(seed=seed,beta=beta,warm=warm,val=val,steps=len(a),
                          trace=base64.b64encode(zlib.compress(a.tobytes(),9)).decode())),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('#',torch.__version__,torch.cuda.get_device_name(),sum(x.numel() for x in ViT().parameters()),flush=True)
    inputs = data()
    for k,seed in enumerate(SEEDS):
        for beta,warm in ARMS[k:]+ARMS[:k]:
            run(seed,beta,warm,*inputs)
