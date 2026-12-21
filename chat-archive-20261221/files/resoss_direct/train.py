"""Learn a first-activation policy by exact expectation over the 23 x 6 causal actions."""
from data import *
import torch,time
from torch import nn
torch.set_num_threads(3)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
DEV='cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS=32
SNAPS=(6,10,14,18,22,26,30,32)
ACTIONS=[.07,.15,.28,.45,.70,1.]
CANDIDATES=[('direct',273),('free',273),('freq',273),('tail',273),('direct',419),('direct',991)]
def tensors():
    with np.load(WORK/'off_learn0.npz') as p,np.load(WORK/'off_learn1.npz') as q:
        z=torch.as_tensor(np.stack([p['z'],q['z']]),device=DEV)
        v=torch.as_tensor(np.stack([p['v'],q['v']]),device=DEV)
    w=torch.tensor(ACTIONS,device=DEV,dtype=v.dtype)
    L=w*(w*v[:,:,:,0,None]-2*v[:,:,:,1,None])
    aux=torch.stack([L,(L>0).double(),torch.relu(L-.02),(L<=-.01).double(),
                     (L<0).double()],dim=-1).float()
    mean=z.mean((0,1,2));sd=z.std((0,1,2)).clamp(min=1.e-4)
    return ((z-mean)/sd).clamp(-5.,5.),aux,mean,sd

def opt(name,seed,z,cost,mean,sd):
    torch.manual_seed(seed)
    split=name.startswith('split')
    kind=name.replace('split','') or 'direct'
    levels=torch.tensor(ACTIONS,device=DEV)
    net=nn.Sequential(nn.Linear(24,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,2 if split else 7)).to(DEV)
    with torch.no_grad():
        net[4].bias[0]=-4. if split else 4.8
        if split:net[4].bias[1]=-.8
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.003)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(optim,EPOCHS,eta_min=.0006)
    # Constraints are in unnormalized moment form. The moving multipliers see
    # conditional violations only after aggregation over an entire epoch.
    use1=kind in ['direct','freq']
    use2=kind in ['direct','tail']
    lf=torch.full((2,),.85 if use1 else 0.,device=DEV)
    lc=torch.full((2,),14. if use2 else 0.,device=DEV)
    start=time.perf_counter()
    label=name+str(seed)
    rows=[]
    for ep in range(1,EPOCHS+1):
        sums=torch.zeros((2,6),device=DEV)
        for idx in torch.randperm(z.shape[1],device=DEV).split(512):
            optim.zero_grad(set_to_none=True)
            logits=net(z[:,idx])
            if split:
                hazard=torch.sigmoid(logits[:,:,:,0])
                center=.07+.93*torch.sigmoid(logits[:,:,:,1:])
                width=.14-.055*ep/EPOCHS
                level=torch.softmax(-.5*((center-levels)/width)**2,dim=-1)
                wait=1.-hazard
                act=hazard[:,:,:,None]*level
            else:
                p=torch.softmax(logits,dim=-1)
                wait,act=p[:,:,:,0],p[:,:,:,1:]
            s=torch.cumprod(wait,dim=-1)
            reach=torch.cat([torch.ones_like(s[:,:,:1]),s[:,:,:-1]],dim=2)
            prob=reach[:,:,:,None]*act
            terms=(cost[:,idx]*prob[:,:,:,:,None]).sum((1,2,3))
            mass=prob.sum((1,2,3))
            delta,wrong,excess,real,success=terms.unbind(-1)
            loss=delta-.09*real-.02*success
            loss=loss+lf*(wrong-.034*mass)+lc*(excess-.00045*mass)
            loss=loss.sum()/(2*len(idx))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
            sums+=torch.cat([terms.detach(),mass.detach()[:,None]],-1)
        sch.step()
        mass=sums[:,-1].clamp(min=1.)
        fail=sums[:,1]/mass
        tail=sums[:,2]/mass
        for i in (0,1):
            rows.append(dict(name=label,epoch=ep,domain=i,activation=(mass[i]/z.shape[1]).item(),
              wrong=fail[i].item(),excess=tail[i].item(),mean_delta=(sums[i,0]/z.shape[1]).item(),
              useful=(sums[i,4]/z.shape[1]).item(),material=(sums[i,3]/z.shape[1]).item(),
              lambda_freq=lf[i].item(),lambda_tail=lc[i].item()))
        if use1:lf=(lf+4.*(fail-.034).clamp(-.03,.06)).clamp(.03,6.)
        if use2:lc=(lc+3500.*(tail-.00045).clamp(-.00045,.0015)).clamp(.5,120.)
        if ep in SNAPS:
            state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
            np.savez(WORK/f'{label}_{ep}.npz',mean=mean.cpu().numpy(),sd=sd.cpu().numpy(),**state)
        if ep in (6,18,32):
            print(label,ep,'active,wrong,sl',[(round(r['activation'],3),round(r['wrong'],3),
                                           round(r['excess'],6)) for r in rows[-2:]],flush=True)
    print(label,'seconds',round(time.perf_counter()-start,1),flush=True)
    return rows
if __name__=='__main__':
    import sys
    print(DEV,flush=True)
    args=tensors()
    rows=[]
    split='--split' in sys.argv
    for kind,seed in CANDIDATES:
        name=('split'+('' if kind=='direct' else kind)) if split else kind
        rows.extend(opt(name,seed,*args))
        write('training_split' if split else 'training',rows)
