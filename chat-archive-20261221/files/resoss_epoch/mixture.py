"""Post-hoc: separate loss of mean prediction from the empirical Jensen gap.
Re-run the same branch trajectories, use double precision in the final forward pass."""
from common import *
from branches import PATHS,EPOCHS,sample
from torch.nn import functional as F
def run(task,r):
    k=16
    x,y,xt,yt=data(task,r,('x','y','xt','yt'))
    xt,yt=xt.double(),yt.double()
    with np.load(OUT/f'branch_{task}_{r}.npz')as d:
        w,v=ten(d['w0']),ten(d['v0'])
        records={m:d[m][:,0]for m in d.files if '_16_'in m}
    rows=[];terminals=[];early=[]
    for mode in ('rr','iid'):
        idx=batches(len(x),EPOCHS,PATHS,mode,noise_seed(task,r,1))
        ends=dict.fromkeys((1,8,24,40))
        blocks,_=sample(task,x,y,w,v,idx,BASE[task],ends)
        targets={name:(ten(windows(k)[name],torch.float64)[:,None,None]*blocks[-k:]).sum(0)
                 for name in ('mean','kay')}
        smoothed={(j,k0):blocks[j-k0:j].mean(0) for j in ends for k0 in (1,4) if k0<=j}
        for name,W in {**targets,**ends,**smoothed}.items():
            _,z=fwd(xt[None],*unpack(W,xt.size(1)))
            costs=loss(task,z,yt[None])

            if task==2:
                ref=.5*(z.mean(0)-yt).square().mean()
            else:
                # use log p(true class) to avoid rounding predicted probabilities to zero
                if task==0:lp=(yt*z.log_softmax(-1)).sum(-1)
                else:lp=F.logsigmoid((2*yt-1)*z).squeeze(-1)
                ref=(np.log(PATHS)-lp.logsumexp(0)).mean()
            gap=costs.mean()-ref
            assert gap>=-1e-13
            if task==2:
                assert abs(float(gap)-.5*float(z.var(0,unbiased=False).mean()))<1e-13
            if name in smoothed:
                j,k0=name
                early.append(dict(task=task,r=r,sampler=mode,epoch=8+j,K=k0,risk=costs.mean().item(),
                           mixture=ref.item(),gap=gap.item()))
                continue
            if name in ends:
                terminals.append(dict(task=task,r=r,sampler=mode,epoch=8+name,
                       risk=costs.mean().item(),mixture=ref.item(),gap=gap.item()))
                continue
            err=float(np.abs(costs.cpu().numpy()-records[f'{mode}_{k}_{name}']).max())
            assert err<3e-6,err
            rows.append(dict(task=task,r=r,sampler=mode,K=k,method=name,risk=costs.mean().item(),
                             mixture=ref.item(),gap=gap.item(),replay=err))
        del blocks
    return rows,terminals,early
if __name__=='__main__':
    t=time.perf_counter()
    for task in range(3):
        rows=[];end=[];early=[]
        for r in range(420,428):
            a,b,c=run(task,r)
            rows.extend(a);end.extend(b);early.extend(c)
        write(f'early_{task}',early)
        write(f'terminal_{task}',end)
        write(f'mixture_{task}',rows)
        print(task,round(time.perf_counter()-t,1),flush=True)
