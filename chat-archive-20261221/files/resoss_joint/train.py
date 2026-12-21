"""Matched training with and without the trajectory-level excess penalty."""
from data import *
import time,torch
from torch import nn
torch.set_num_threads(3)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
EPOCHS=26
BATCH=256

class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(24,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        return self.head(self.rnn(x)[0][:,N:,:]).squeeze(-1)

def tensors(split,w):
    d=read(split)
    if split=='train':d={k:v[BLOCK:] for k,v in d.items()}
    a,pre,pos=d['a'],d['pre'],d['pos']
    b=np.einsum('ij,jk->ik',base_input(a,pre,pos),w,optimize=False)
    x=torch.empty((len(a),2*N,24),device=DEVICE)
    for j in range(0,len(a),512):
        k=slice(j,j+512)
        x[k]=torch.as_tensor(features(a[k],pre[k],pos[k],b[k]),device=DEVICE)
    y=torch.as_tensor(d['y']-b,device=DEVICE,dtype=torch.float32)
    return x,y

def loss(d,y,weight):
    inc=(d*(d-2*y)).mean(1)
    h=torch.relu(inc-TOL)
    if weight=='square':return (inc+8*h+32*h.square()).mean()
    if weight=='joint':return (inc+6*h+18*torch.relu(inc-.06)).mean()
    return (inc+weight*h).mean()

def train(seed,weight,trainset,valset,tag=None):
    x,y=trainset
    vx,vy=valset
    torch.manual_seed(seed)
    net=Corrector().to(DEVICE)
    name=(tag or (weight if isinstance(weight,str) else ('tail' if weight else 'mse')))+str(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00025)
    start=time.perf_counter()
    rows=[]
    best=np.inf
    for epoch in range(1,EPOCHS+1):
        net.train()
        for idx in torch.randperm(len(x),device=DEVICE).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss(net(x[idx]),y[idx],weight).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        sch.step()
        with torch.no_grad():
            net.eval()
            pred=torch.cat([net(t) for t in vx.split(BATCH)])
            e=loss(pred,vy,weight).item()
            if not np.isfinite(e):raise ValueError('nonfinite validation risk')
            delta=(pred*(pred-2*vy)).mean(1)
            rows.append(dict(model=name,epoch=epoch,weight=weight,objective=e,
                          val_gain=float(-100*delta.mean()/vy.square().mean()),
                          val_violation=float((delta>TOL).float().mean())))
            if e<best:
                best=e
                at=epoch
                state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
        if epoch in (1,10,20,EPOCHS):
            print(name,epoch,'gain',round(rows[-1]['val_gain'],3),'harm',round(rows[-1]['val_violation'],4),flush=True)
    np.savez(WEIGHTS/f'{name}.npz',**state)
    for v in rows:v['chosen']=int(v['epoch']==at)
    print(name,'best',at,'seconds',round(time.perf_counter()-start,1),flush=True)
    return rows

if __name__=='__main__':
    import sys
    controls='--controls' in sys.argv
    print(DEVICE,torch.__version__,flush=True)
    w=np.load(WEIGHTS/'history.npy')
    trainset=tensors('train',w)
    valset=tensors('val',w)
    rows=[]
    for seed in SEEDS:
        for wt in ((0.,8.,'square') if controls else ('joint',)):
            rows.extend(train(seed,wt,trainset,valset))
            write('training_controls' if controls else 'training',rows)
