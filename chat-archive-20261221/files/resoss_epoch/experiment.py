"""Full training with paired readouts and separate validation seeds."""
from common import *
KSET=(4,8,16)
# constant and cosine multiplier to 1% of initial raw step size
RATES=((.01,.03,.06,.12,.18),(.001,.003,.01,.03,.09),(.0003,.001,.003,.01,.03))
STEPS=32
METHODS=('last','end','mean','kay','hann','ramp','ema','iidlag','rrlag')
RULES=[(m,k)for m in METHODS for k in ((1,)if m=='last'else KSET)]
def grid(task):
    return [(a,h)for h in (0,1)for a in RATES[task]]
def schedule(task,m):
    t=np.arange(STEPS*m)/(STEPS*m-1.)
    return np.column_stack([eta*(np.ones_like(t) if not cos else .505+.495*np.cos(np.pi*t))
          for eta,cos in grid(task)])
def train_candidates(task,mode,splits,seeds):
    dat=[data(task,r) for r in splits]
    n=len(dat[0][0]);m=n//B; C=len(grid(task));S=len(splits);L=len(seeds)
    x=torch.stack([q[0]for q in dat])
    y=torch.stack([q[1]for q in dat])
    seq=np.stack([batches(n,STEPS,1,mode,noise_seed(task,r,seed+10)).reshape(STEPS*m,B)
                for r in splits for seed in seeds],axis=1)
    seq=ten(seq,torch.long)
    which=torch.arange(S,device=DEV).repeat_interleave(L)[:,None]
    w=torch.stack([a[2][s]for a in dat for s in seeds]).repeat_interleave(C,0)
    v=torch.zeros_like(w)
    param=w.size(-1)
    decay=ten([2./(k*m+1.)for k in KSET])[:,None,None]
    ema=w[None].repeat(len(KSET),1,1)
    sched=ten(schedule(task,m))[:,:,None].repeat(1,S*L,1)
    bars=[];ends=[]
    for j in range(STEPS):
        monitor=j>=STEPS-max(KSET)
        if monitor: acc=torch.zeros_like(w,dtype=torch.float64)
        for t in range(j*m,(j+1)*m):
            if monitor:acc+=w
            # For a stationary input the EMA has mean age (km-1)/2 updates.
            ema.add_(decay*(w[None]-ema))
            ids=seq[t]
            xb=x[which,ids].repeat_interleave(C,0)
            yb=y[which,ids].repeat_interleave(C,0)
            w,v=step(task,xb,yb,w,v,sched[t])
        if monitor:
            bars.append(acc/m);ends.append(w)
    bars=torch.stack(bars);ends=torch.stack(ends)
    values=[]
    for name,k in RULES:
        if name=='last':u=w
        elif name=='end':u=ends[-k:].mean(0)
        elif name=='ema':u=ema[KSET.index(k)]
        else:u=(ten(windows(k)[name],torch.float64)[:,None,None]*bars[-k:]).sum(0).float()
        values.append(u.view(S,L,C,param))
    return torch.stack(values,dim=3)
def score_many(task,x,y,w):
    out=[]
    for p in w.split(160):
        l,a,_=evalset(task,x[None],y[None],p)
        out.append(torch.stack([l,a],1))
    z=torch.cat(out,0).cpu().double().numpy()
    return z
def choose(val):
    # shape (learning rate x schedule, readout)
    pick={}
    for name in METHODS:
        pairs=[(j,q) for j in range(len(val))for q,(method,k)in enumerate(RULES)if method==name]
        i,j=min(pairs,key=lambda x:val[x])
        assert np.isfinite(val[i,j]),(name,val[i,j])
        pick[name]=(i,j)
    j=RULES.index(('mean',8))
    idx=np.argmin(val[:5,j])
    for name in METHODS:
        pick[name+'_same']=(idx,RULES.index((name,1 if name=='last'else 8)))
    return pick
def group(task,mode,splits):
    validation=train_candidates(task,mode,splits,[0,1])
    opt=[];tuning=[]
    for r,tensor in zip(splits,validation):
        x,y=data(task,r,('xv','yv'))
        val=score_many(task,x,y,tensor.flatten(0,2))[:,0].reshape(2,len(grid(task)),len(RULES))
        val[~np.isfinite(val)]=np.inf
        opt.append(choose(val.mean(0)))
        np.savez(OUT/f'tune_{task}_{mode}_{r}.npz',val=val,
                 names=np.array(list(opt[-1])),chosen=np.array(list(opt[-1].values())))
    del validation
    # Selection is complete before the test split is loaded.
    states=train_candidates(task,mode,splits,[2])
    rows=[]
    for r,tensor,pick in zip(splits,states,opt):
        x,y=data(task,r,('xt','yt'))
        chosen=torch.stack([tensor[0,i,j]for (i,j)in pick.values()])
        results=score_many(task,x,y,chosen)
        assert np.isfinite(results).all()
        for (name,(i,j)),(l,a)in zip(pick.items(),results):
            eta,cos=grid(task)[i]
            rows.append(dict(task=task,sampler=mode,r=r,method=name,eta=eta,cos=cos,K=RULES[j][1],
                        loss=l,metric=a))
    return rows
def main():
    start=time.perf_counter()
    for task in range(3):
        for mode in ('rr','iid'):
            table=[]
            for st in (500,510):
                table.extend(group(task,mode,list(range(st,st+10))))
                print(task,mode,st,round(time.perf_counter()-start,2),flush=True)
            write(f'test_{task}_{mode}',table)
if __name__=='__main__':main()
