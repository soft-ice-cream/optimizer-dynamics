"""Matched CUDA trials, learning from noisy recordings only."""
import os
os.environ["MKL_THREADING_LAYER"]="SEQUENTIAL"
from inputs import *
import time,sys,torch
from torch import nn
torch.set_num_threads(3)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
BATCH=512
EPOCHS=14
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(32,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        with np.load(WEIGHTS/'wide273.npz') as f:
            w={k:torch.from_numpy(v) for k,v in f.items()}
        w['rnn.weight_ih_l0']=nn.functional.pad(w['rnn.weight_ih_l0'],(0,8))
        self.load_state_dict(w)
    def forward(self,x):
        return self.head(self.rnn(x)[0][:,N:]).squeeze(-1)
def tensors(mode,stage):
    n=32768 if stage=='learn' else 2048
    x=torch.empty((n*2,192,32),device=DEVICE)
    y=torch.empty((n*2,H),device=DEVICE)
    for i in (0,1):
        d=read(stage+str(i))
        for j in range(0,n,BATCH):
            k=slice(j,j+BATCH)
            z,b=batch(d,k,mode)
            ix=slice(i*n+j,i*n+j+BATCH)
            x[ix]=torch.as_tensor(z)
            y[ix]=torch.as_tensor(d['y'][k]-b)
    return x,y
def objective(u,y):
    diff=(u*(u-2*y)).mean(1)
    return (diff+6*torch.relu(diff-.02)+18*torch.relu(diff-.06)).mean()
def train_one(mode,seed):
    tag=mode+str(seed);t0=time.time()
    torch.manual_seed(seed)
    net=Net().to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0002)
    x,y=tensors(mode,'learn')
    vx,vy=tensors(mode,'dev')
    rows=[];best=np.inf
    for e in range(1,EPOCHS+1):
        net.train()
        for ind in torch.randperm(len(x),device=DEVICE).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss=objective(net(x[ind]),y[ind]);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            u=torch.cat([net(xx) for xx in vx.split(BATCH)])
            z=objective(u,vy).item()
            delta=(u*(u-2*vy)).mean(1)
            rows.append(dict(tag=tag,epoch=e,dev_objective=z,dev_delta=delta.mean().item(),positive=(delta>0).float().mean().item()))
            if z<best:
                best,epoch=z,e
                state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    for r in rows:r['chosen']=int(r['epoch']==epoch)
    np.savez(WEIGHTS/(tag+'.npz'),**state)
    write('train_'+tag,rows)
    print(tag,'epoch',epoch,'obj',round(best,5),'sec',round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    setup=dict(device=DEVICE,torch=torch.__version__,cuda=torch.version.cuda)
    if DEVICE=='cuda':setup['gpu']=torch.cuda.get_device_name(0)
    print(setup,flush=True)
    for mode,seed in RUNS:
        if len(sys.argv)>1 and mode+str(seed) not in sys.argv[1:]:continue
        train_one(mode,seed)
        if DEVICE=='cuda':setup['peak_allocated']=torch.cuda.max_memory_allocated()
        (OUT/'runtime.json').write_text(json.dumps(setup,indent=2))
