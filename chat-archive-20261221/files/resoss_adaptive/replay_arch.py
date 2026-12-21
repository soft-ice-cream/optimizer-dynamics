"""Residual calibration of analytic likelihood factors; all features observable."""
from replay_learn import *
class Residual(nn.Module):
    def __init__(self,dim,width=16,p=.1):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(19,width),nn.SiLU(),nn.Dropout(p),nn.Linear(width,5))
        for v in self.gate[-1].parameters():
            nn.init.zeros_(v)
    def forward(self,x,g):
        # Node-wise measurement statistics, plus weakly edge-specific geometry.
        q=x[...,9:17]
        r=x[...,17:]
        extras=torch.stack([x[...,7],x[...,8],torch.log1p(x[...,2]+x[...,3])],-1)
        u=torch.cat([q,r,extras],-1)
        w=self.gate(u)
        gain=torch.exp(1.25*torch.tanh(.4*w[...,:2]))
        damping=torch.exp(.65*torch.tanh(.3*w[...,2:4]))
        drift=.275+.25*torch.tanh(w[...,4])
        h=gain*damping
        loc=(gain*x[...,:2]-.5*h*x[...,2:4]).sum(-1)+drift*x[...,4]
        root=h.sqrt()
        pair=(g*root[...,None,:]*root[:,:,None,:,:]).sum(-1)
        return netgraph.star_logits(loc,pair,rounds=5)
def learn(d,seed,width=16,steps=240,bs=48,lr=.003,drop=.1,wd=.02):
    x,g,t=d
    i,j=netgraph._edge_idx(x.shape[1])
    rng=np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        model=Residual(x.shape[-1],width,drop)
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.04*lr)
        for k in range(steps):
            ix=torch.from_numpy(rng.integers(len(x),size=bs))
            opt.zero_grad(set_to_none=True)
            logits=model(x[ix],g[ix])[:,i,j]
            loss=F.binary_cross_entropy_with_logits(logits,t[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sch.step()
        if not torch.isfinite(loss):raise ArithmeticError('Bad residual objective')
    return model.eval()
def fixed(test):
    from replay_alt import correct_reference
    return correct_reference(test)
def run_arch():
    out=[]
    for i in (0,1,2,4):
        path=CACHE/prefix(i+20)
        test=loadpath(path/'test.npz')
        target=test[-1].numpy()
        seed=1705800000+i*5000
        ext=loadpath(CACHE/prefix(23)/'test.npz') if i==1 else None
        for name in ('bp','wave','condition','mean','real','prior'):
            if name!='bp':
                train=loadpath(path/(name+'.npz'))
                model=learn(train,seed)
                pred=predict(model,test)
            else:pred=fixed(test)
            out.append(dict(i=i,t=i,name=name,**metrics(target,pred)))
            if ext is not None:
                p=predict(model,ext) if name!='bp' else fixed(ext)
                out.append(dict(i=i,t=3,name=name,**metrics(ext[-1].numpy(),p)))
        save('replay_arch_dev',out)
        print(i,[(z['t'],z['name'],round(float(z['loss']),6),round(float(z['auc']),6))for z in out if z['i']==i],flush=True)
if __name__=='__main__':run_arch()
