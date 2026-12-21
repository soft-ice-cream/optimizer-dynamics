"""Matched-size causal GRUs for controlled input ablation. Run in the Torch environment."""
from neural import torch,nn,DEV,SEEDS,OUT,W,np,time,json

def load(s):
    with np.load(W/f'dr_{s}.npz') as f:
        return tuple(torch.tensor(f[k],device=DEV) for k in ('x','y'))

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer('mask',(torch.arange(11)<n).float())
        self.rnn=nn.GRU(11,48,batch_first=True)
        self.head=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        return self.head(self.rnn(x*self.mask)[0][:,96:])[:,:,0]

@torch.no_grad()
def errors(net,d):
    x,y=d
    pred=torch.cat([net(a) for a in x.split(512)])
    return (pred-y).square().mean(1)

def fit(seed,key,n,train,val,test,same):
    torch.manual_seed(seed)
    x,y=train
    net=Net(n).to(DEV)
    best=100.
    epochs=28
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0004)
    start=time.perf_counter()
    for ep in range(epochs):
        for i in torch.randperm(len(x),device=DEV).split(256):
            loss=(net(x[i])-y[i]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        sch.step()
        score=errors(net,val).mean().item()
        if score<best:
            best=score
            epoch=ep+1
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    prefix=val[0][:16]
    tail=prefix.clone()
    tail[:,128:]=100.
    torch.testing.assert_close(net(prefix)[:,:32],net(tail)[:,:32],rtol=0,atol=0)
    torch.save({k:v.cpu() for k,v in state.items()},OUT/f'dr_{key}_{seed}.pt')
    e=errors(net,test).cpu().numpy()
    a=errors(net,same).cpu().numpy()
    np.savez_compressed(OUT/f'loss_{key}_{seed}.npz',test=e,same=a)
    print(key,seed,best,epoch,round(time.perf_counter()-start,2),flush=True)
    return dict(model=key,seed=seed,valid=best,epoch=epoch,parameters=sum(p.numel() for p in net.parameters()))
if __name__=='__main__':
    sets=[load(k) for k in ('train','val','test','same')]
    rows=[]
    for seed in SEEDS:
        for key,n in [('raw',4),('candidate',8),('evidence',11)]:
            rows.append(fit(seed,key,n,*sets))
            (OUT/'transfer_training.json').write_text(json.dumps(rows,indent=2))
