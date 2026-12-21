"""Train against either observed or variance-reduced labels. Identical inference graph at deployment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import *
from physics.generate import read_phys
from nets import cm,cap,MLP
from projection import star,power

DEST=WEIGHTS/'control'
DEST.mkdir(parents=True,exist_ok=True)
METHODS=('plain','cv','clock','linear','mean','marg','cross','noforce','twice',
         'cart','orbit','flow','orbitmean','step','fullstep','linstep','three','four')
GAPS=(1,2,4,8)
WIDTH=32
def dot(a,b):return (a*b).sum(-1)
def risk(d,g,m):
    """Squared prediction error averaged analytically over X and Y, before optional clipping."""
    A,B,C=m.unbind(-2)
    return 1.+dot(d,d)+dot(g,g)+2*(dot(d,cm(g,A)-B)-dot(g,C))
def contrast(d,g,delta):
    """Difference of two affine risks, on the same network. All derivatives pass through d and g."""
    da,db,dc=delta.unbind(-2)
    return 2*(dot(d,cm(g,da)-db)-dot(g,dc))
def sphere(z):return z/torch.sqrt(1.+power(z))
class Regressor(nn.Module):
    """Runs with an affine or a fully nonlinear observation head, all with the same phase anchors."""
    def __init__(self,arch='affine',width=WIDTH):
        super().__init__()
        self.arch=arch
        self.affine=arch in ('affine','stats')
        if arch=='stats':self.encoder=MLP(103,width,width)
        else:self.encoder=nn.GRU(15,width,batch_first=True)
        h=width+3+(0 if self.affine else 2)
        self.head=MLP(h,width,2 if arch=='nonlinear' else 4)
        self.register_buffer('grid',torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]))
    def context(self,z,time):
        a=self.encoder(z) if self.arch=='stats' else self.encoder(z)[1][-1]
        return torch.cat((a[:,None,:].expand(-1,time.shape[1],-1),time),-1)
    def nonlinear(self,h,x):
        y=self.head(torch.cat((h,x),-1))
        if self.arch=='hybrid':y=y[...,:2]+cm(y[...,2:],x)
        return cap(y)
    def coefs(self,h):
        if self.affine:
            z=self.head(h)
            return sphere(z[...,:2]),sphere(z[...,2:])
        # Fourier coefficients 0,1 of a four point quadrature. No simulator arguments enter here.
        a=h[:,:,None,:].expand(-1,-1,4,-1)
        grid=self.grid[None,None,:,:].expand(a.shape[0],a.shape[1],-1,-1)
        y=self.nonlinear(a,grid)
        return y.mean(-2),cm(y,star(grid)).mean(-2)
    def forward(self,z,time,x,clip=True):
        h=self.context(z,time)
        if not self.affine:return self.nonlinear(h,x)
        d,g=self.coefs(h)
        y=d+cm(g,x)
        return cap(y) if clip else y
    def objective(self,z,time,x,y,m,mraw,mode):
        h=self.context(z,time)
        if self.affine:
            d,g=self.coefs(h)
            return risk(d,g,m).mean()
        loss=(self.nonlinear(h,x)-y).square().sum(-1).mean()
        if mode=='plain':return loss
        d,g=self.coefs(h)
        return loss+contrast(d,g,m-mraw).mean()

def build_inputs(hist,visible,device,arch):
    f=encode(hist,visible,gaps=GAPS,k=2)
    feature=f['hist' if arch=='stats' else 'aligned']
    x=f['rfk']
    return [tensor(t,device) for t in (feature,f['time'],x)],complex_of(f['v0'])[:,None]
def train_data(arch,device):
    ds=read_phys('train')
    hist,visible=input_arrays(ds)
    inp,rotation=build_inputs(hist,visible,device,arch)
    A=unit(hist[:,[-1],0].astype(complex))**2
    B=unit(hist[:,[-1],1].astype(complex))
    y=pair(complex_of(target(ds))*B.conj()).astype('f')
    with np.load(WORK/'train_control.npz') as record:
        # Local coordinates at the last observed pair: X'=X conj(A), Y'=Y conj(B).
        factor=np.stack([A.conj(),B.conj(),A*B.conj()],-1)
        labels={k:tensor(pair(record[k]*factor).astype('f'),device) for k in record.files}
    for extra in (WORK/'train_orbit.npz',WORK/'train_step.npz'):
        if not extra.exists():continue
        with np.load(extra) as record:
            labels.update({k:tensor(pair(record[k]*factor).astype('f'),device) for k in record.files})
    y=tensor(y,device)
    assert (inp[2]-labels['plain'][:,:,0]).abs().max()<5.e-6
    assert (y-labels['plain'][:,:,1]).abs().max()<5.e-6
    return (*inp,y,labels)
def eval_data(arch,tag,device):
    ds=read_phys(tag)
    inp,rot=build_inputs(*input_arrays(ds),device,arch)
    y=tensor(pair(complex_of(target(ds))*rot.conj()).astype('f'),device)
    return (*inp,y)
def parts(n,rep):
    assert 0<n<=8192 and rep>=0
    g=np.random.default_rng(661901)
    idx=g.permutation(8192)
    if n==8192:return idx
    assert (rep+1)*n<=8192
    return idx[n*rep:n*(rep+1)]
def label(arch,n,rep,method):
    return '%s_%05d_%02d_%s'%(arch,n,rep,method)
def learn(arch,n,rep,method,tr,val,epochs,lr,bs,device,save=True):
    assert method in METHODS
    if arch not in ('affine','stats') and method in ('mean','twice','orbitmean'):
        raise ValueError('Only unbiased moment differences support the nonlinear residual')
    ind=tensor(parts(n,rep),device)
    z,t,x,y,labels=tr
    all_train=[a[ind] for a in (z,t,x,y,labels[method],labels['plain'])]
    vz,vt,vx,vy=val
    seed=637301+97*rep
    torch.manual_seed(seed)
    net=Regressor(arch).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.04*lr)
    best=float('inf');trace=[];start=time.perf_counter()
    key=label(arch,n,rep,method)
    for epoch in range(epochs):
        net.train()
        trloss=0
        for idx in torch.randperm(n,device=device).split(bs):
            loss=net.objective(*[a[idx] for a in all_train],mode=method)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            trloss=trloss+loss.detach()*(len(idx)/n)
        anneal.step()
        net.eval()
        with torch.no_grad():
            out=net(vz,vt,vx)
            mse=(out-vy).square().sum(-1).mean().item()
            trm=trloss.item()
        if not np.isfinite([mse,trm]).all():raise FloatingPointError((key,epoch,mse,trm))
        trace.append([epoch+1,trm,mse])
        if mse<best:
            best=mse
            best_epoch=epoch+1
            params={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    entry=dict(arch=arch,n=n,rep=rep,method=method,seed=seed,epochs=epochs,lr=lr,bs=bs,
         params=param_count(net),dev=best,best=best_epoch,last=mse,seconds=round(time.perf_counter()-start,4))
    print('%-28s best %3d %.6f last %.6f %.2fs'%(key,best_epoch,best,mse,entry['seconds']),flush=True)
    if save:
        np.savez_compressed(DEST/f'{key}.npz',**params,trace=np.asarray(trace))
        (DEST/f'{key}.json').write_text(json.dumps(entry,indent=2))
    return entry
def restore(key,device):
    args=json.loads((DEST/f'{key}.json').read_text())
    net=Regressor(args['arch'])
    with np.load(DEST/f'{key}.npz') as archive:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in archive.items() if k!='trace'})
    return net.to(device).eval()
def predict(history,visible,arch='affine',method='cv',n=256,rep=0,device='cpu'):
    """Returns complex predictions using only the two observed histories and the four references."""
    model=restore(label(arch,n,rep,method),device)
    inp,rotation=build_inputs(history,visible,device,arch)
    with torch.no_grad():
        return complex_of(model(*inp).cpu().numpy())*rotation
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arch',choices=('affine','stats','nonlinear','hybrid'))
    p.add_argument('methods',nargs='+',choices=METHODS)
    p.add_argument('--n',type=int,default=256)
    p.add_argument('--reps',type=int,default=1)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--epochs',type=int,default=64)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--lr',type=float,default=.004)
    p.add_argument('--device',default=DEVICE)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if a.epochs!=64 and not a.pilot:
        DEST=WEIGHTS/f'control{a.epochs}'
        DEST.mkdir(parents=True,exist_ok=True)
    tr=train_data(a.arch,a.device)
    dev=eval_data(a.arch,'dev',a.device)
    print(a.arch,a.device,a.n,a.methods,flush=True)
    for rep in range(a.start,a.reps):
        for method in a.methods:
            key=label(a.arch,a.n,rep,method)
            if a.resume and (DEST/f'{key}.json').exists():continue
            learn(a.arch,a.n,rep,method,tr,dev,a.epochs,a.lr,a.batch,a.device,not a.pilot)
