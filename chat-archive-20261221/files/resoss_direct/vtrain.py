"""Gradient over first-stop probabilities and counterfactual costs of the actual energy allocation."""
from data import *
import torch,time
from torch import nn
torch.set_num_threads(3)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
DEV='cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS=32
def tensors():
    data=[read('grid_learn'+str(i)) for i in (0,1)]
    z,v=[torch.as_tensor(np.stack([d[k] for d in data]),device=DEV) for k in ('z','v')]
    s=torch.tensor([.08,.16,.24,.32],device=DEV,dtype=v.dtype)
    x=s*(s*v[:,:,:,:,0,None]-2*v[:,:,:,:,1,None])
    cost=torch.stack((x,(x>0).double(),torch.relu(x-.02),(x<=-.01).double(),(x<0).double()),dim=-1).float()
    prior=4.*(z[:,:,:,23]-np.log(11.))
    mean=z.mean((0,1,2));sd=z.std((0,1,2)).clamp(min=1.e-4)
    return ((z-mean)/sd).clamp(-5.,5.),prior,cost,mean,sd

def run(kind,seed,z,prior,cost,mean,sd):
    torch.manual_seed(seed)
    name=kind+str(seed)
    net=nn.Sequential(nn.Linear(24,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,10)).to(DEV)
    with torch.no_grad():
        net[4].weight.mul_(.1)
        net[4].bias.zero_()
        net[4].bias[0]=-1.
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0003)
    freq=kind in ('v','vfreq')
    tail=kind in ('v','vtail')
    p0=.038;h0=.00020
    l=torch.full((2,),1.1 if freq else 0.,device=DEV)
    m=torch.full((2,),40. if tail else 0.,device=DEV)
    rows=[]
    for epoch in range(1,EPOCHS+1):
        sums=torch.zeros((2,6),device=DEV)
        for ix in torch.randperm(z.shape[1],device=DEV).split(512):
            opt.zero_grad(set_to_none=True)
            y=net(z[:,ix])
            stop=torch.sigmoid((y[:,:,:,0]+prior[:,ix])/(.48-.34*epoch/EPOCHS))
            survival=torch.cumprod(1.-stop,dim=-1)
            reach=torch.cat((torch.ones_like(survival[:,:,:1]),survival[:,:,:-1]),2)
            k=torch.softmax(y[:,:,:,1:6]*1.6,dim=-1)
            s=torch.softmax(y[:,:,:,6:]*1.6,dim=-1)
            prob=(reach*stop)[:,:,:,None,None]*k[:,:,:,:,None]*s[:,:,:,None,:]
            q=(cost[:,ix]*prob[...,None]).sum((1,2,3,4))
            mass=prob.sum((1,2,3,4))
            delta,bad,excess,material,success=q.unbind(-1)
            loss=delta-.09*material-.02*success+l*(bad-p0*mass)+m*(excess-h0*mass)
            (loss.sum()/(2*len(ix))).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            sums+=torch.cat((q.detach(),mass.detach()[:,None]),1)
        schedule.step()
        mass=sums[:,-1].clamp(min=1.)
        f=sums[:,1]/mass
        h=sums[:,2]/mass
        for i in (0,1):
            rows.append(dict(name=name,epoch=epoch,domain=i,activation=(mass[i]/z.shape[1]).item(),
              wrong=f[i].item(),excess=h[i].item(),mean_delta=(sums[i,0]/z.shape[1]).item(),
              useful=(sums[i,4]/z.shape[1]).item(),material=(sums[i,3]/z.shape[1]).item(),
              lambda_freq=l[i].item(),lambda_tail=m[i].item()))
        if freq:l=(l+9.*(f-p0).clamp(-.02,.04)).clamp(.08,7.)
        if tail:m=(m+16000.*(h-h0).clamp(-.0002,.0007)).clamp(5.,300.)
        if epoch%4==0:
            state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
            np.savez(WORK/f'{name}_{epoch}.npz',mean=mean.cpu().numpy(),sd=sd.cpu().numpy(),**state)
    print(name,[(round(r['activation'],4),round(r['wrong'],4),round(r['excess'],6)) for r in rows[-2:]],flush=True)
    return rows
if __name__=='__main__':
    args=tensors()
    rows=[]
    for kind,seed in [('v',273),('v',419),('v',991),('vfreq',273),('vtail',273),('vfree',273)]:
        rows.extend(run(kind,seed,*args))
        write('vtraining',rows)
