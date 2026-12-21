"""Conditional spread of predictions with and without exact reshuffling of a finite dataset."""
from common import *
PATHS=64
KSET=(4,8,16,32)
EPOCHS=40
def prefix(task,x,y,w,lr,r):
    ids=ten(batches(len(x),8,1,'rr',noise_seed(task,r,0)),torch.long)
    v=torch.zeros_like(w)
    for j in ids.flatten(0,1):
        w,v=step(task,x[j],y[j],w,v,lr)
    return w,v
def modes(task,x,y,w):
    u,v=unpack(w,x.shape[1])
    g,q,_=build(task,x.cpu().double().numpy(),y.cpu().double().numpy(),
                u[0].cpu().double().numpy(),v[0].cpu().double().numpy())
    l,V=np.linalg.eigh(q.T@q/len(x))
    return l[-4:],V[:,-4:],(g-g.mean(0))@V[:,-4:]
def sample(task,x,y,w0,v0,idx,lr,endpoints=None):
    ids=ten(idx,torch.long)
    w=w0.expand(PATHS,-1);v=v0.expand_as(w)
    bars=[];bounds=[w.double()+BETA/(1-BETA)*v.double()];jump=0.
    for blocks in ids:
        acc=torch.zeros_like(w,dtype=torch.float64)
        for j in blocks:
            acc+=w
            w,v=step(task,x[j],y[j],w,v,lr)
        bars.append(acc/len(blocks))
        if endpoints is not None and len(bars) in endpoints:
            endpoints[len(bars)]=w.double()
        bounds.append(w.double()+BETA/(1-BETA)*v.double())
    avg=torch.stack(bars)
    assert torch.isfinite(avg).all()
    return avg,torch.stack(bounds)
def transfers(l,lr,m,k,w):
    # Impulse in the step t gradient affects positions only from t+1 onward.
    T=EPOCHS*m
    weights=np.zeros(T)
    weights[-k*m:]=np.repeat(w/m,m)
    a=1+BETA-lr*l
    out=np.zeros((T+2,len(l)))
    for j in range(T-1,-1,-1):
        out[j]=weights[j]+a*out[j+1]-BETA*out[j+2]
    return -lr*out[1:T+1].reshape(EPOCHS,m,len(l))
def variance(Y,l):
    return .5*(Y.var(axis=0,ddof=1)*l).sum()
def run(task,r):
    x,y,s,xt,yt=data(task,r,('x','y','s','xt','yt'))
    m=len(x)//B
    lr=BASE[task]
    w0,v0=prefix(task,x,y,s[0:1],lr,r)
    l,V,h=modes(task,x,y,w0)
    sigma=(h*h).mean(0)
    rows=[];details=dict(l=l,V=V,sigma=sigma,w0=w0.cpu().numpy(),v0=v0.cpu().numpy())
    for mode in ('rr','iid'):
        idx=batches(len(x),EPOCHS,PATHS,mode,noise_seed(task,r,1))
        # Use the same sampled indices in frozen additive and real networks.
        grad_noise=h[idx].mean(3)
        avg,z=sample(task,x,y,w0,v0,idx,lr)
        bar=avg.cpu().numpy()@V
        edge=(z[:-1]-z[1:]).cpu().numpy()@V/((lr/(1-BETA))*m*l)
        details.update({mode+'_bar':bar,mode+'_edge':edge})
        for k in KSET:
            weights=windows(k)
            for name in ('mean','kay','hann'):
                weight=weights[name]
                R=transfers(l,lr,m,k,weight)
                sim=np.einsum('emq,emrq->rq',R,grad_noise)
                if mode=='rr':
                    f=m*(R**2).sum((0,1))-(R.sum(1)**2).sum(0)
                else:f=(m-1)*(R**2).sum((0,1))
                exact=.5*(l*sigma*f).sum()/(len(x)-1)
                ybar=np.einsum('i,ijk->jk',weight,bar[-k:])
                boundary=np.einsum('i,ijk->jk',weight,edge[-k:])
                resid=ybar-boundary
                true,ed,leak=map(lambda u:variance(u,l),(ybar,boundary,resid))
                W=(ten(weight,torch.float64)[:,None,None]*avg[-k:]).sum(0)
                # Center parameters before evaluating the nonlinear loss to separate bias and dispersion.
                ltest,stat,p=evalset(task,xt[None],yt[None],W.float())
                lc=evalset(task,xt[None],yt[None],W.mean(0,keepdim=True).float())[0].item()
                spread=float(p.double().var(0,unbiased=True).sum(-1).mean())
                rows.append(dict(task=task,r=r,sampler=mode,K=k,method=name,exact=exact,
                             linear=variance(sim,l),modal=true,boundary=ed,remainder=leak,
                             cross=true-ed-leak,predvar=spread,test=ltest.double().mean().item(),
                             center=lc,dispersion=ltest.double().mean().item()-lc,stat=stat.double().mean().item()))
                details[f'{mode}_{k}_{name}']=np.column_stack([ltest.cpu().numpy(),stat.cpu().numpy(),sim])
        del avg,z
    np.savez(OUT/f'branch_{task}_{r}.npz',**details)
    write(f'trace_{task}_{r}',rows)
    return rows
if __name__=='__main__':
    start=time.perf_counter();rows=[]
    for r in range(*map(int,sys.argv[1:])):
        for task in range(3):
            rows.extend(run(task,r))
            print(task,r,round(time.perf_counter()-start,2),flush=True)
