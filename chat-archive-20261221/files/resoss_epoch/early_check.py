"""Post-hoc replication and tuned controls. See early_plan.md for fixed comparisons."""
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent/'out'
SPLITS=range(600,620)
def prepare():
    import numpy as np
    from data import split
    for r in SPLITS:np.savez(OUT/f'data_0_{r}.npz',**split(0,r))

def train():
    from common import data,torch,ten,DEV,np,batches,noise_seed,step,windows,write,B
    from experiment import grid,score_many
    m=67
    T=m*9
    g=grid(0)
    C=len(g)
    ks=(1,2,4,8)
    eks=(.25,.5,*ks)
    # k=1 and k=2 have identical symmetric windows. Reuse the very same tensors.
    rules=[('last',1)]+[(nm,k)for nm in ('mean','kay','hann')for k in ks]+[('ema',k)for k in eks]
    def run(splits,seeds):
        dat=[data(0,r)for r in splits]
        n=len(dat[0][0]);assert n//B==m
        S=len(splits);L=len(seeds)
        x=torch.stack([w[0]for w in dat])
        y=torch.stack([w[1]for w in dat])
        seq=ten(np.stack([batches(n,9,1,'rr',noise_seed(0,r,j+10)).reshape(T,B)
                        for r in splits for j in seeds],axis=1),torch.long)
        which=torch.arange(S,device=DEV).repeat_interleave(L)[:,None]
        w=torch.stack([a[2][j]for a in dat for j in seeds]).repeat_interleave(C,0)
        v=torch.zeros_like(w)
        t=np.arange(T)/(T-1.)
        lr=ten(np.stack([eta*(.505+.495*np.cos(np.pi*t) if cos else np.ones_like(t))
                         for eta,cos in g],1))[:,:,None].repeat(1,S*L,1)
        ema=w[None].repeat(len(eks),1,1)
        new=ten([2./(m*k+1.)for k in eks])[:,None,None]
        bars=[]
        for i,ids in enumerate(seq):
            if i%m==0:acc=torch.zeros_like(w,dtype=torch.float64)
            acc+=w
            ema.add_(new*(w[None]-ema))
            xb=x[which,ids].repeat_interleave(C,0)
            yb=y[which,ids].repeat_interleave(C,0)
            w,v=step(0,xb,yb,w,v,lr[i])
            if (i+1)%m==0:bars.append(acc/m)
        bars=torch.stack(bars)
        out=[]
        for name,k in rules:
            if name=='last':u=w
            elif name=='ema':u=ema[eks.index(k)]
            elif k<=2:u=bars[-k:].mean(0).float()
            else:u=(ten(windows(k)[name],torch.float64)[:,None,None]*bars[-k:]).sum(0).float()
            out.append(u.reshape(S,L,C,-1))
        return torch.stack(out,3)
    rows=[]
    for r0 in (600,610):
        splits=range(r0,r0+10)
        valstates=run(splits,[0,1])
        opts=[]
        for r,W in zip(splits,valstates):
            x,y=data(0,r,('xv','yv'))
            v=score_many(0,x,y,W.flatten(0,2))[:,0].reshape(2,C,len(rules))
            assert np.isfinite(v).all()
            a=v.mean(0)
            def best(nm,k0=None):
                return min(((i,j)for i in range(C)for j,(name,k) in enumerate(rules)
                            if nm==name and (k0 is None or k==k0)),key=lambda p:a[p])
            pick={name:best(name)for name in ('last','mean','kay','hann','ema')}
            pick['one']=best('mean',1)
            i=g.index((.06,0))
            pick['one_fixed']=(i,rules.index(('mean',1)))
            pick['last_fixed']=(i,0)
            opts.append(pick)
            np.savez(OUT/f'earlygrid_{r}.npz',val=v,names=np.array(list(pick)),
                     choices=np.array(list(pick.values())))
        del valstates
        teststates=run(splits,[2])
        for r,W,pick in zip(splits,teststates,opts):
            x,y=data(0,r,('xt','yt'))
            q=score_many(0,x,y,torch.stack([W[0,i,j]for i,j in pick.values()]))
            assert np.isfinite(q).all()
            for (name,(i,j)),(loss,acc)in zip(pick.items(),q):
                eta,cos=g[i]
                rows.append(dict(r=r,method=name,eta=eta,cos=cos,K=rules[j][1],loss=loss,acc=acc))
        print(r0,flush=True)
    write('earlytest',rows)

def report():
    import numpy as np
    import pandas as pd
    from scipy.stats import binomtest
    d=pd.read_csv(OUT/'earlytest.csv',float_precision='round_trip')
    assert len(d)==160 and not d.duplicated(['r','method']).any()
    for r in SPLITS:
        with np.load(OUT/f'earlygrid_{r}.npz')as g:
            mat=g['val'].mean(0)
            ids=dict(zip(g['names'],g['choices']))
            for name,cols in dict(last=[0],one=[1],mean=range(1,5),kay=range(5,9),
                                  hann=range(9,13),ema=range(13,19)).items():
                pair=tuple(ids[name])
                assert mat[pair]==mat[:,cols].min() and pair[1]in cols
            assert tuple(ids['last_fixed'])==(2,0) and tuple(ids['one_fixed'])==(2,1)
    y=d.pivot(index='r',columns='method',values='loss')
    # CPU independent double-precision confirmation of the fixed-rate contrast.
    from audit import batches,model,metrics
    pairs=[]
    for r in SPLITS:
        with np.load(OUT/f'data_0_{r}.npz')as w:
            x,truth,xt,yt,u=[w[k]for k in ('x','y','xt','yt','s')]
        a=u[2:3].copy()
        vel=np.zeros_like(a)
        avg=np.zeros_like(a)
        m=len(x)//16
        # Same sequence prefix: PCG64 permutes the rows independently.
        for t,j in enumerate(batches(0,'rr',r,2,len(x))[:9*m]):
            if t>=8*m:avg+=a/m
            h,z,v=model(a,x[j]);h=h[0];v=v[0];z=z[0]
            p=np.exp(z-z.max(1,keepdims=True))
            e=p/p.sum(1,keepdims=True)-truth[j]
            gu=x[j].T@((e@v[:-1].T)*(1-h*h))
            gv=np.c_[h,np.ones(16)].T@e
            vel=.9*vel-.06*np.r_[gu.ravel(),gv.ravel()]/16
            a+=vel
        costs=metrics(0,model(np.vstack((a,avg)),xt)[1],yt)[0]
        pairs.append(dict(r=r,last64=costs[0],one64=costs[1],
                   err_last=costs[0]-y.loc[r,'last_fixed'],err_one=costs[1]-y.loc[r,'one_fixed']))
    cpu=pd.DataFrame(pairs)
    cpu.to_csv(OUT/'earlycpu.csv',index=False)
    error=cpu[['err_last','err_one']].abs().max().max()
    print('fixed CPU replay: max discrepancy',error,'wins',sum(cpu.one64<cpu.last64))
    assert error<1.e-4
    rows=[]
    for a,b in [('one_fixed','last_fixed'),('one','last'),('one','ema'),('kay','mean')]:
        diff=y[a]-y[b]
        w=int((diff<0).sum());l=int((diff>0).sum())
        p=binomtest(w,w+l).pvalue if (w+l)else 1.
        rows.append(dict(method=a,ref=b,loss=y[a].mean(),ref_loss=y[b].mean(),
                         pct=100*diff.mean()/y[b].mean(),wins=w,losses=l,ties=20-w-l,p=p))
    q=pd.DataFrame(rows)
    i=q.p.sort_values().index
    q.loc[i,'holm']=np.minimum(1.,np.maximum.accumulate(q.p.loc[i].values*np.arange(4,0,-1)))
    q.to_csv(OUT/'earlytests.csv',index=False)
    print(q.to_string(index=False))
    print(d.groupby('method')[['loss','acc','cos','K']].mean())
if __name__=='__main__':{'data':prepare,'run':train,'report':report}[sys.argv[1]]()
