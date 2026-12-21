"""Gradient variance of a scalar BCE with common paths, including a Conv1d network in train mode."""
from scalar_fit import *
B=24
M=48
def grads(model,x,w,y,c):
    f=model(x).reshape(-1,len(w))
    bce=(F.softplus(-c*y*f)*w).sum(1).mean()
    r=torch.autograd.grad(bce,tuple(model.parameters()))
    return torch.cat([p.flatten() for p in r]).detach()
def variance(C):
    return float(((C-C.mean(0))**2).sum()/(len(C)-1))
def measure(device):
    torch.manual_seed(840000000)
    # Normalization fixed independently of the training samples and lambda.
    model=Conv(1).double().to(device)
    rows=[];bias={}
    xgrid=2.**(-np.arange(1,7))
    for mode in ('bn','eval'):
        model.train(mode=='bn')
        for layer in model.modules():
            if isinstance(layer,nn.BatchNorm1d):layer.reset_running_stats()
        for lam in xgrid:
            for law in ('independent','pair','triple'):
                f=ss.generate(840002000,.06,lam,law,total=M*B).reshape(M,B,1,192)/1.5
                a,b=ss.target(law)
                w,y=[torch.as_tensor(z,dtype=torch.float64,device=device) for z in (a,b)]
                X=torch.as_tensor(f,device=device)
                for scaled in (True,False):
                    c=.25*lam**2 if scaled else 1.
                    with torch.enable_grad():
                        data=torch.stack([grads(model,x,w,y,c) for x in X]).cpu().numpy()
                    v=variance(data)
                    rows.append(dict(mode=mode,lam=lam,law=law,scaled=int(scaled),c=c,
                        trace=v,normalized=v/c**4,gradient_norm=np.linalg.norm(data.mean(0)),
                        batch=B,batches=M,params=data.shape[1]))
            print(mode,lam,round(rows[-2]['normalized'],6),flush=True)
        # Zero coupling with a balanced, grouped batch makes the linear part vanish.
        f=ss.generate(840004000,.06,.0625,'triple',total=B)
        u=torch.as_tensor(f.reshape(-1,1,192)/1.5,device=device)
        p=model(u).reshape(-1,3)
        q=model(u.reshape(-1,3,1,192)[:,[1,0,2]].reshape(-1,1,192)).reshape(-1,3)
        bias[mode+'_swap']=float((p-q[:,[1,0,2]]).abs().max().detach().cpu())
        z=model(u.reshape(-1,3,1,192)[:,2:3].expand(-1,3,-1,-1).reshape(-1,1,192)).reshape(-1,3)
        bias[mode+'_zero']=float((.5*(z[:,0]+z[:,1])-z[:,2]).abs().max().detach().cpu())
    slopes=[]
    for mode in ('bn','eval'):
        for scaled in (0,1):
            for law,expected in zip(('independent','pair','triple'),(4,6,8)):
                vals=[r for r in rows if r['mode']==mode and r['law']==law and r['scaled']==scaled]
                v=np.log([r['trace'] for r in vals])
                slope=float(np.polyfit(np.log(xgrid[-4:]),v[-4:],1)[0])
                goal=expected*scaled
                slopes.append(dict(mode=mode,scaled=scaled,law=law,expected=goal,power=slope))
                print(mode,scaled,law,round(slope,4),flush=True)
    save('triple_gradients',rows);save('triple_slopes',slopes)
    record('triple_check',dict(device=device,**bias))
    assert max(bias.values())<1.e-9
    assert all(abs(r['power']-r['expected'])<.4 for r in slopes)
if __name__=='__main__':measure(configure())
