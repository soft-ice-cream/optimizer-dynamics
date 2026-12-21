"""Paired one-time velocity removal. Same batch streams, no parameter retuning."""
from replay import *
import csv
def repeat(t0,v,ind,x,y,xt,yt,u,eta,beta):
    t=t0.repeat(N,1)
    v=v.repeat(N,1)
    monitor_x=x[:128][None].expand(N,-1,-1)
    monitor_y=y[:128][None].expand(N,-1,-1)
    losses=[loss(t,monitor_x,monitor_y)]
    shifts=[(t-t0)@u]
    for j in range(H):
        v=beta*v-eta*grad(t,x[ind[j]],y[ind[j]])
        t=t+v
        losses.append(loss(t,monitor_x,monitor_y))
        shifts.append((t-t0)@u)
    logits=fwd(t,xt[None].expand(N,-1,-1))[1]
    ce=-(torch.log_softmax(logits,-1)*yt).sum(2).mean(1)
    acc=(logits.argmax(-1)==yt.argmax(-1)).float().mean(1)
    return dict(loss=torch.stack(losses).cpu().numpy(),shift=torch.stack(shifts).cpu().numpy(),
                ce=ce.cpu().numpy(),acc=acc.cpu().numpy())
def evaluate():
    assert H==32
    tic=time.perf_counter()
    with np.load(P/'data.npz')as d:x,y,xt,yt=[ten(d[k])for k in ('x','y','xt','yt')]
    for j,s in enumerate(sorted(P.glob('state_*.npz'))):
        with np.load(s)as z:
            t=ten(z['t'])[None,:]
            v=ten(z['v'])[None,:]
            u=ten(z['u'])
            eta,beta=float(z['eta']),float(z['beta'])
            idx=np.random.default_rng(int(z['seed'])).integers(len(x),size=(H,N,B))
            ind=torch.as_tensor(idx,device=device)
            keep=repeat(t,v,ind,x,y,xt,yt,u,eta,beta)
            off=repeat(t,v-(v@u)*u,ind,x,y,xt,yt,u,eta,beta)
            with np.load(P/s.name.replace('state_','paths_'))as d:
                for k in ('loss','shift'):assert np.allclose(keep[k],d[k],atol=1e-5)
            assert all(np.isfinite(a).all()for a in [*keep.values(),*off.values()])
            np.savez(P/s.name.replace('state_','act_'),**{'keep_'+k:v for k,v in keep.items()},
                     **{'off_'+k:v for k,v in off.items()})
        if (j+1)%18==0:print(j+1,round(time.perf_counter()-tic,2),flush=True)
    assert j+1==108
if __name__=='__main__':evaluate()
