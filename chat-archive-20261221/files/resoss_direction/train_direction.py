"""Fit the whole correction GRU on GPU, leaving the trigger GRU untouched."""
from data import *
from predict import weight
import torch
from torch import nn
import time
torch.set_num_threads(3)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS=10
TRIALS=[(k,s) for s in SEEDS for k in ['mse','tail','angle','both']]
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(24,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.load_state_dict({k:torch.from_numpy(v) for k,v in weight('wide273').items()})
    def forward(self,x):
        return self.head(self.rnn(x)[0][:,N:]).squeeze(-1)
def limit(b,x):
    # Each budget absorbs later consumption once exhausted. Project the output-power
    # budget first, then shorten at the first squared-norm overflow and stop.
    def before(c):
        return nn.functional.pad(torch.cumsum(c[:,:-1],1),(1,0))
    left=.4*H-before(torch.relu(x*(x+2*b)))
    radius=torch.where(left>0,torch.sqrt((b.square()+left).clamp_min(1e-14)),b.abs())
    v=torch.clamp(x,min=-radius-b,max=radius-b)
    left=.25*H-before(v.square())
    bound=torch.where(left>0,torch.sqrt(left.clamp_min(1e-14)),0.)
    return torch.clamp(v,min=-bound,max=bound)
def batch_data(stage):
    parts=[]
    for i in range(2):
        d=read(stage+str(i))
        z=read('gate_'+stage+str(i))
        ids=np.flatnonzero(z['main']<H)
        b=z['b'][ids]
        x=features(d['a'][ids],d['pre'][ids],d['pos'][ids],b)
        mask=np.arange(H)>=z['main'][ids,None]
        parts.append([x,b,d['y'][ids]-b,mask,np.full(len(ids),i)])
    print(stage,'active',*[len(t[0]) for t in parts],flush=True)
    return [torch.as_tensor(np.concatenate(p),device=DEVICE) for p in zip(*parts)]
def costs(net,ds,ix):
    x,b,r,mask,domain=[p[ix] for p in ds]
    d=limit(b,net(x).double()*mask)
    a=d.square().mean(1)
    B=(d*r).mean(1)
    gain=.254*(.254*a-2*B)
    margin=B/(a+1.e-8).sqrt()
    angle=.18*.055*nn.functional.softplus((.02-margin)/.055)
    tail=4.*torch.relu(gain-.02)
    return torch.stack((gain,angle,tail,(B<=0).double(),(gain>0).double(),a),1)
def train(tag,seed,learn,dev):
    t0=time.perf_counter()
    torch.manual_seed(seed)
    name=tag+str(seed)
    net=Net().to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00004)
    weights=torch.tensor([1.,float(tag in ('angle','both')),float(tag in ('tail','both'))],device=DEVICE)
    best=np.inf
    out=[]
    for epoch in range(1,EPOCHS+1):
        net.train()
        for ix in torch.randperm(len(learn[0]),device=DEVICE).split(256):
            opt.zero_grad(set_to_none=True)
            score=costs(net,learn,ix)
            loss=(score[:,:3]*weights).sum(1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        with torch.no_grad():
            net.eval()
            t=torch.cat([costs(net,dev,i) for i in torch.arange(len(dev[0]),device=DEVICE).split(512)])
            summary=torch.stack([t[dev[-1]==j].mean(0) for j in (0,1)]).cpu().numpy()
        # Same ranking criterion for all heads. Never consult calibration or test records.
        val=summary[:,:3].sum(1).mean()
        for i,(dl,ang,tail,bad,err,power) in enumerate(summary):
            out.append(dict(model=name,epoch=epoch,domain=i,mse_delta=dl,angle=ang,tail=tail,
                       wrong_sign=bad,wrong=err,energy=power,objective=val))
        if val<best:
            best,at=val,epoch
            state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    np.savez(WEIGHTS/f'{name}.npz',**state)
    for row in out:row['chosen']=int(row['epoch']==at)
    print(name,at,round(float(best),6),round(time.perf_counter()-t0,2),'s',flush=True)
    return out
if __name__=='__main__':
    info=dict(device=DEVICE,torch=torch.__version__,cuda=torch.version.cuda)
    if DEVICE=='cuda':info['gpu']=torch.cuda.get_device_name(0)
    print(info,flush=True)
    learn=batch_data('learn');dev=batch_data('dev')
    rows=[]
    for tag,seed in TRIALS:
        rows+=train(tag,seed,learn,dev)
        write('training',rows)
        if DEVICE=='cuda':info['peak_allocated']=int(torch.cuda.max_memory_allocated())
        (OUT/'runtime.json').write_text(json.dumps(info,indent=2))
