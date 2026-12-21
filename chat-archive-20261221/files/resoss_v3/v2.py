"""Reproduce the v2 readouts from frozen weights; no v2 source edits."""
import sys
from pathlib import Path
import torch
import numpy as np
from data import ROOT, N, WORK, OUT, SIZES, REGIMES, path
V2=ROOT.parent/'resoss_v2'
sys.path[:0]=[str(V2),str(ROOT.parent/'resoss_analysis')]
import resoss
from resoss import SEEDS,features,controls,TAU
from fit import DEV,restore,ridge
from sweep import estimate
from signals import dataset
import reverse_probe as rp

def oracle(x,h,band,f,C):
    # Same zero-initialized pole bank as v2 with the exact integrated carrier.
    # No phase innovations, clean sinusoids, or offsets are supplied.
    def modal(x,h,n,direction,known,gamma,sweep):
        gain=x.new_tensor(gamma)
        t=torch.arange(x.shape[1],device=x.device)
        v=x[:,:,None]*torch.exp(-1j*C[:,:,None]*x.new_tensor([1.,2.]))
        lag=t[15:n:16,None]-t[None,:n]
        w=torch.exp(-lag.clamp_min(0)[:,:,None]*gain)*(lag>=0)[:,:,None]*(-2*torch.expm1(-gain))
        z=torch.stack([v[:,:n,k]@w[:,:,k].T.to(v.dtype) for k in (0,1)],2)
        k=2-direction
        end=n+h-1
        lag=end[:,None]-t
        now=(v[:,:,k]*torch.exp(-gain[k]*lag.clamp_min(0))*(lag>=0)).sum(1)*(-2*torch.expm1(-gain[k]))
        rot=torch.exp(1j*direction*C[torch.arange(len(x),device=x.device),end])
        return z,now,rot,f
    old=resoss.modal
    try:
        resoss.modal=modal
        return features(x,h,N,band,controls=False)
    finally:
        resoss.modal=old

def train_root(models):
    result=[]
    for seed,(co,*_) in zip(SEEDS,models):
        make=lambda i:dataset(4096,100*seed+10+i,DEV,direction=1)
        fit=make(1)
        if DEV=='cuda':
            assert (ridge(fit['full'][:4096],fit['target'][:4096])-co['full']).abs().max().item()<.0001
        coef=ridge(rp.design(fit,True)[:4096],fit['target'][:4096])
        tab=rp.table_fit(make(2),co['base'],coef,True)
        scale=rp.tune(make(3),co['base'],coef,True,tab)
        result.append((coef,tab,scale))
    return result

@torch.no_grad()
def run(band):
    models=[restore(V2/'models'/f'all_{band}_{s}.pt') for s in SEEDS]
    roots=train_root(models) if band==1 else []
    for split in SIZES:
        records=[]
        for mode in REGIMES:
            with np.load(path(mode,band,split)) as batch:
                x,h,f,C=[torch.as_tensor(batch[k],device=DEV) for k in ('x','h','f','C')]
                f=f.float()
            fs,v=estimate(x[:,:N],1.5545861721038818)
            static=features(x,h,N,band,controls=False)
            moving=features(x,h,N,band,known=fs,sweep=v,controls=False)
            perfect=oracle(x,h,band,f,C)
            if mode=='fixed':
                ref=features(x,h,N,band,known=f,controls=False)
                assert (ref['full']-perfect['full']).abs().mean().item()<1.e-4
            rec={'static_f':static['pitch'],'chirp_f':fs}
            for prefix,ft in [('static',static),('chirp',moving),('oracle',perfect)]:
                for j,(co,net,table,cal) in enumerate(models):
                    b,d,g=controls(ft,co,net,table,['six','risk'])
                    for m in ('six','risk'):
                        pred=b+cal[m][.05]['scale']*g[m]*d
                        rec.setdefault(prefix+'_'+m,[]).append(pred)
                    if band==1:
                        coef,tab,scale=roots[j]
                        b,dr=rp.predict(ft,co['base'],coef,True,tab)
                        rec.setdefault(prefix+'_root',[]).append(b+dr*scale)
            records.append({k:(torch.stack(z,1) if isinstance(z,list) else z).cpu().numpy() for k,z in rec.items()})
        np.savez(WORK/f'v2_{band}_{split}.npz',**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
        print(DEV,band,split,len(records),flush=True)

if __name__=='__main__':
    for band in (1,2): run(band)
