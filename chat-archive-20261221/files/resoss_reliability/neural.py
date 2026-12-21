"""Causal GRU and a pair of regime-specific heads. No sign given at inference."""
import torch
from torch import nn
from pathlib import Path
import numpy as np
import time
import json
ROOT=Path(__file__).resolve().parent
W=ROOT/'work'
OUT=ROOT/'results'
DEV='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3)
SEEDS=[273,419,991]
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False

def data(s):
    with np.load(W/f'{s}.npz') as f:
        x,y=f['x'],f['y']
    sign=np.broadcast_to(np.arange(x.shape[1])>=x.shape[1]//2,x.shape[:2])
    return (torch.tensor(x.reshape(-1,192,4),device=DEV),
            torch.tensor(y.reshape(-1,96),device=DEV),
            torch.tensor(sign.reshape(-1).copy(),device=DEV))

class GRU(nn.Module):
    def __init__(self,multi):
        super().__init__()
        self.rnn=nn.GRU(4,48,batch_first=True)
        self.head=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2 if multi else 1))
    def forward(self,x):
        return self.head(self.rnn(x)[0][:,96:])

@torch.no_grad()
def apply(net,x):
    return torch.cat([net(a) for a in x.split(512)])

def run(training,valid,multi,seed):
    torch.manual_seed(seed)
    X,Y,S=training
    net=GRU(multi).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=0.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,28,eta_min=.0004)
    label='two' if multi else 'direct'
    def loss(pred,y,s):
        chosen=torch.where(s[:,None],pred[:,:,-1],pred[:,:,0])
        return (chosen-y).square().mean()
    best=100.
    t=time.perf_counter()
    for epoch in range(28):
        for i in torch.randperm(len(X),device=DEV).split(256):
            opt.zero_grad(set_to_none=True)
            err=loss(net(X[i]),Y[i],S[i])
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        sched.step()
        val=loss(apply(net,valid[0]),valid[1],valid[2]).item()
        if val<best:
            best=val
            ep=epoch+1
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    torch.save({k:v.cpu() for k,v in state.items()},OUT/f'gru_{label}_{seed}.pt')
    # Ensure no lookahead at inference.
    a=valid[0][:8]
    b=a.clone()
    b[:,112:]=1e3
    assert torch.equal(net(a)[:,:16],net(b)[:,:16])
    print(DEV,label,seed,best,ep,round(time.perf_counter()-t,2),flush=True)
    for s in ('nominal','shift'):
        xx,yy,ss=data(s)
        pred=apply(net,xx).cpu().numpy().reshape(6,-1,96,2 if multi else 1)
        np.save(W/f'{s}_{label}_{seed}.npy',pred)
    return dict(seed=seed,model=label,epoch=ep,valid=best,params=sum(p.numel() for p in net.parameters()))

if __name__=='__main__':
    train,val=data('train'),data('val')
    result=[]
    for multi in [False,True]:
        for seed in SEEDS:
            result.append(run(train,val,multi,seed))
            (OUT/'training.json').write_text(json.dumps(result,indent=2))
