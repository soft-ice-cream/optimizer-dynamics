"""Precision follow-up for every flagged Digits trajectory.
GPU original float32 shaped exactly as experiment.py. Independent vectorized
torch.float64 replay uses common.step and original NumPy inputs.
"""
from common import *
from experiment import train_candidates,score_many,schedule,grid,STEPS,RULES
sys.path.insert(0,str(ROOT))
import audit

def local_test(d,rate,ids,wg,vg,mode,r):
    """Evaluate the same map on the same state; compare also to an autonomous rollout."""
    ids=ids.cpu().numpy()
    wg,vg=(torch.stack(t).cpu().numpy() for t in (wg,vg))
    y=d['y'];x=d['x'];n=len(ids)
    base,cos=grid(0)[rate]
    U=d['s'].copy()
    V=np.zeros_like(U)
    def update(w,v):
        a=w[:,1040:].reshape(3,17,10)
        h=np.tanh(xb@w[:,:1040].reshape(3,65,16))
        z=h@a[:,:16]+a[:,16:17]
        p=np.exp(z-z.max(2,keepdims=True))
        p/=p.sum(2,keepdims=True)
        delta=p-y[idx]
        gu=xb.transpose(0,2,1)@((delta@a[:,:16].transpose(0,2,1))*(1-h*h))
        gv=np.concatenate([h,np.ones_like(h[:,:,:1])],2).transpose(0,2,1)@delta
        g=np.column_stack((gu.reshape(3,-1),gv.reshape(3,-1)))/16
        vel=.9*v-lr*g
        return w+vel,vel
    out=[]
    for t,idx in enumerate(ids):
        lr=base*(.01+.99*np.cos(.5*np.pi*t/(n-1))**2 if cos else 1.)
        xb=x[idx]
        wt,vt=update(wg[t],vg[t])
        U,V=update(U,V)
        for s in range(3):
            out.append(dict(sampler=mode,r=r,seed=s,step=t+1,
                      local_w=abs(wt[s]-wg[t+1,s]).max(),local_v=abs(vt[s]-vg[t+1,s]).max(),
                      accumulated=abs(U[s]-wg[t+1,s]).max()))
    return out

def run():
    with (OUT/'audit.csv').open(encoding='utf8') as f:
        keys=('val0_delta','val1_delta','test_loss_delta')
        flags=[a for a in csv.DictReader(f) if max(abs(float(a[k])) for k in keys)>=1.e-4]
    assert all(a['task']=='0' for a in flags)
    groups=sorted({(a['sampler'],int(a['split']))for a in flags})
    rows=[];local=[]
    for mode,r in groups:
        sels=[a for a in flags if (a['sampler'],int(a['split']))==(mode,r)]
        picks={a['method']:(int(a['grid_index']),int(a['readout_index']))for a in sels}
        idx={i for i,j in picks.values()}
        assert len(idx)==1
        rate=idx.pop()
        a=r//10*10
        splits=list(range(a,a+10))
        with np.load(OUT/f'data_0_{r}.npz') as f:
            d=dict(f)
        with np.load(OUT/f'tune_0_{mode}_{r}.npz') as f:
            val=f['val']
        # FP64 propagation and double readout.
        x,y,w=[ten(d[k],torch.float64)for k in ('x','y','s')]
        m=len(x)//B
        steps=ten(schedule(0,m)[:,rate],torch.float64)
        v=torch.zeros_like(w)
        ids=ten(np.stack([audit.batches(0,mode,r,s,len(x)) for s in range(3)],1),torch.long)
        ema={k:w.clone() for k in (4,8,16)}
        ends=[];means=[];wg=[w];vg=[v]
        for t,j in enumerate(ids):
            if t%m==0:acc=torch.zeros_like(w)
            acc+=w
            for k in ema:
                ema[k].add_(2/(k*m+1)*(w-ema[k]))
            w,v=step(0,x[j],y[j],w,v,steps[t])
            wg.append(w);vg.append(v)
            if (t+1)%m==0:
                ends.append(w)
                means.append(acc/m)
        local.extend(local_test(d,rate,ids,wg,vg,mode,r))
        del wg,vg
        states=[]
        for _,j in picks.values():
            name,k=RULES[j]
            if name=='last':p=w
            elif name=='ema':p=ema[k]
            elif name=='end':p=torch.stack(ends[-k:]).mean(0)
            else:
                q=ten(windows(k)[name],torch.float64)
                p=(q[:,None,None]*torch.stack(means[-k:])).sum(0)
            states.append(p)
        U=torch.stack(states,1)
        for seeds in ([0,1],[2]):
            states32=train_candidates(0,mode,splits,seeds)[r-a]
            tag='t' if seeds==[2] else 'v'
            xt,yt=(ten(d[k+tag],torch.float64)for k in ('x','y'))
            for j,s in enumerate(seeds):
                res64=evalset(0,xt[None],yt[None],U[s])[0].cpu().numpy()
                cpu=audit.replay(d,0,mode,r,s,picks)
                if s<2:
                    raw=score_many(0,xt.float(),yt.float(),states32.flatten(0,2))[:,0].reshape(2,10,25)
                else:
                    with np.load(OUT/f'tune_0_{mode}_{r}.npz')as d2:
                        st=torch.stack([states32[0,i,q] for i,q in d2['chosen']])
                        test=dict(zip(d2['names'],score_many(0,xt.float(),yt.float(),st)[:,0]))
                for a1,l in zip(sels,res64):
                    name=a1['method']
                    i,q=picks[name]
                    ref32=val[s,i,q] if s<2 else float(a1['test_loss'])
                    pred32=raw[s,i,q] if s<2 else test[name]
                    rows.append(dict(sampler=mode,r=r,seed=s,method=name,fp32_abs=abs(ref32-pred32),
                                     fp64_abs=abs(cpu[name][0]-l)))
        print(mode,r,len(rows),flush=True)
    write('replay_flags',rows)
    a,b=(max(row[k]for row in rows)for k in ('fp32_abs','fp64_abs'))
    print('max FP32 and FP64 discrepancy',a,b)
    write('one_step',local)
    e=max(max(z['local_w'],z['local_v']) for z in local)
    print('FP64 one-step max absolute error',e,'flagged full readouts at 1e-6',
          sum(row['fp64_abs']>=1e-6 for row in rows))
    assert a<1.e-6 and e<1.e-12
if __name__=='__main__':run()
