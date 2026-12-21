"""Diagnostic follow-up to the observed reverse geometry, not a confirmatory run.
The old weights remain untouched. Only solve small ridge systems and scalar
six-bin calibration problems. A new test stream, with paired observations.
"""
from diagnose import V2,SEEDS,DEV,restore,write,ratio,mean
from resoss import unit
from signals import dataset
from fit import ridge,optimal
import torch


def design(d,half):
    x=d['full']
    if not half: return x
    # Columns are already returned to the physical endpoint frame.
    # A follows the last target-band estimate extrapolated by the carrier.
    a=unit(d['base'][:,0,None])
    z=x[:,8:]
    return torch.cat((x[:,:8],unit(a+unit(z))*z.abs()),1)


def expert(d,base,coef,half):
    b=d['base']@base
    return b,design(d,half)@coef-b


def table_fit(d,base,coef,half):
    b,v=expert(d,base,coef,half)
    y=d['target']
    n=len(b)//2
    a=((y-b)*v.conj()).real.clone()
    c=v.abs().square()
    a[n:]*=2
    c[n:]*=2
    a[:n]+=.3*((d['broken'][:n]-b[:n])*v[:n].conj()).real
    c[:n]*=1.3
    e=torch.quantile(d['score'],torch.arange(1,6,device=DEV)/6.)
    group=torch.bucketize(d['score'],e)
    M=(group[:,None]==torch.arange(6,device=DEV)).float()
    return e,((M.T@a)/(M.T@c+1.e-8)).clamp(0,1)


def predict(d,base,coef,half,gate):
    b,v=expert(d,base,coef,half)
    edges,weights=gate
    g=weights[torch.bucketize(d['score'],edges)]
    return b,v*g


def tune(d,base,coef,half,gate):
    b,v=predict(d,base,coef,half,gate)
    y=d['target']
    n=len(b)//2
    stats=torch.stack([optimal(b[:n],v[:n],y[:n]),optimal(b[n:],v[n:],y[n:]),
                       optimal(b[:n],v[:n],d['broken'][:n])]).double().cpu()
    g=torch.linspace(0,1,401,dtype=torch.double)
    L=stats@torch.stack([torch.ones_like(g),g,g*g])
    ok=(L[1]<=1.005*L[1,0])&(L[2]<=1.04*L[2,0])
    return float(g[torch.where(ok,L[0]+L[1],torch.inf).argmin()])


@torch.no_grad()
def run():
    ms=16384
    test=dataset(ms,973112,DEV,direction=1)
    err={k:[] for k in ('off','original','root_gate_unchanged','root_recalibrated')}
    rows=[]
    for seed in SEEDS:
        co,_,tab,cal=restore(V2/'models'/f'all_1_{seed}.pt')
        make=lambda i: dataset(4096,100*seed+10+i,DEV,direction=1)
        fit=make(1)
        gate=make(2)
        validation=make(3)
        old_check=ridge(fit['full'][:4096],fit['target'][:4096])
        if DEV=='cuda': assert (old_check-co['full']).abs().max().item()<.0001
        baseline=co['base']
        root_coef=ridge(design(fit,True)[:4096],fit['target'][:4096])
        root_tab=table_fit(gate,baseline,root_coef,True)
        root_scale=tune(validation,baseline,root_coef,True,root_tab)
        old_scale=cal['six'][.05]['scale']
        for k,cc,half,table,scale in [
            ('off',co['full'],False,tab['six'],0.),
            ('original',co['full'],False,tab['six'],old_scale),
            ('root_gate_unchanged',root_coef,True,tab['six'],old_scale),
            ('root_recalibrated',root_coef,True,root_tab,root_scale)]:
            b,v=predict(test,baseline,cc,half,table)
            pred=b+v*scale
            l=(pred-test['target']).abs().square()
            br=(pred[:ms]-test['broken'][:ms]).abs().square()
            loss=torch.stack([l[:ms],l[ms:],br]).double().cpu()
            err[k].append(loss)
            rows.append(dict(seed=seed,method=k,scale=scale,balanced=mean(l),
                              lock=mean(l[:ms]),ind=mean(l[ms:]),broken=mean(br)))
    write('reverse_seeds.csv',rows)
    result=[]
    agg={k:torch.stack(records).mean(0) for k,records in err.items()}
    for h in (0,16,64,128):
        keep=[v==h if h else v>0 for v in test['h'].cpu().chunk(2)]
        keep.append(keep[0])
        grouped=lambda k:[t[m] for t,m in zip(agg[k],keep)]
        for k in agg:
            a=grouped(k)
            r,lo,hi=ratio(a[:2],grouped('original')[:2])
            ri,li,ui=ratio(a[1:2],grouped('off')[1:2])
            row=dict(h=h,method=k,balanced=(mean(a[0])+mean(a[1]))/2,lock=mean(a[0]),
                     ind=mean(a[1]),broken=mean(a[2]),vs_orig=r,lo=lo,hi=hi,
                     ind_off=ri,ind_lo=li,ind_hi=ui)
            result.append(row)
            if h==0:print(row)
    write('reverse.csv',result)


if __name__=='__main__': run()
