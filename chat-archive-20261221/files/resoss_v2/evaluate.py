"""Locked test, adversarial continuations, risk frontiers and transfer checks."""
import csv
import json
import math
from statistics import mean,stdev
from pathlib import Path
import torch
from fit import DEV,ROOT,restore,BUDGETS
from resoss import SEEDS,controls
from signals import dataset

OUT=ROOT/'results'
MODELS=ROOT/'models'
EVAL_SEED=900119
OUT.mkdir(exist_ok=True)


def savecsv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def group_stats(x):
    return [t.mean().item() for t in x]


def ratio(x,y):
    # Paired delta method, stratified by regime. Each element is [N].
    u=sum(a.mean() for a in x)/sum(b.mean() for b in y)
    v=sum((a-u*b).var(unbiased=True)/a.numel() for a,b in zip(x,y))
    se=v.sqrt()/sum(b.mean() for b in y)
    return [t.item() for t in (u,u-1.96*se,u+1.96*se)]


def metrics(data,model,budget=.05):
    co,nets,tables,cal=model
    b,d,gate=controls(data,co,nets,tables)
    g={k:v*cal[k][budget]['scale'] for k,v in gate.items()}
    m=len(b)//2
    y=data['target']
    def loss(p):
        return torch.stack([(p[:m]-y[:m]).abs().square(),(p[m:]-y[m:]).abs().square(),
                            (p[:m]-data['broken'][:m]).abs().square()])
    losses={k:loss(b+a*d) for k,a in g.items()}
    # Diagnostics only: direct ridge fits to old readout bases with unit coordinates.
    for k in ['original','instant']:
        losses[k]=loss(data[k]@co[k])
    return losses,g,b,d


def extract(values,k,idx=None):
    x=torch.stack([v[k] for v in values]).double().cpu()
    if idx is not None: x=x[:,idx]
    return x


def summary(vals,gs,winner,band,label,ids=None):
    agg={}
    raw={}
    for key in vals[0]:
        x=extract(vals,key)
        raw[key]=x
        agg[key]=x.mean(0)
    results=[]
    for key,x in agg.items():
        locked,ind,br=group_stats(x)
        row=dict(band=band,condition=label,method=key,n_each=x.shape[1],winner=winner,
                 lock=locked,ind=ind,broken=br,balanced=.5*(locked+ind),
                 sd=raw[key][:,:2].mean((1,2)).std().item())
        if key in gs[0]:
            zz=extract(gs,key).mean(0)
            row['g_lock'],row['g_ind']=group_stats(zz.chunk(2))
        else: row.update(g_lock=None,g_ind=None)
        for title,a,b in [('vs_winner',x[:2],agg[winner][:2]),('vs_six',x[:2],agg['six'][:2]),
                          ('ind_ratio',x[1:2],agg['off'][1:2]),('break_ratio',x[2:],agg['off'][2:]),
                          ('lock_ratio',x[:1],agg['off'][:1])]:
            row[title],row[title+'_lo'],row[title+'_hi']=ratio(a,b)
        results.append(row)
    return results


def frontier(data,models,band,label):
    # Multipliers change only the reported trade-off, never reselect on test.
    m=len(data['target'])//2
    h=data["h"]
    rows=[]
    for k in ['fixed','six','poly','risk']:
        res=[]
        for model in models:
            co,nn,tables,cal=model
            b,d,gs=controls(data,co,nn,tables,[k])
            v=d*gs[k]
            y=data['target']
            losses=torch.cat([(b-y),(b[:m]-data['broken'][:m])])
            vv=torch.cat([v,v[:m]])
            res.append(torch.stack([losses.abs().square(),2*(losses*vv.conj()).real,vv.abs().square()],1))
        mom=torch.stack(res).double().mean(0).reshape(3,m,3)
        gaps=torch.cat([h,h[:m]]).reshape(3,m)
        for gap in [0,16,64,128]:
            mask=(gaps==gap) if gap else torch.ones_like(gaps,dtype=torch.bool)
            coeff=((mom*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]).cpu()
            for j in range(51):
                t=j/50
                L=coeff@torch.tensor([1.,t,t*t],dtype=torch.double)
                r=L/coeff[:,0]
                rows.append(dict(band=band,condition=label,h=gap,method=k,scale=t,
                       gain_lock=1-r[0].item(),excess_ind=r[1].item()-1,excess_break=r[2].item()-1))
    return rows


@torch.no_grad()
def run():
    cfg=json.loads((MODELS/'validation.json').read_text(encoding='utf8'))
    rows,perseed,stress,budgetrows,curves=[],[],[],[],[]
    cases={'main':{},'short':{'n':128},'long':{'n':1024},'known':{'known':True},
           'low_snr':{'db':-5.},'high_snr':{'db':5.},'higher_f':{'interval':(.102,.116)},
           'drift':{'drift':.005},'wrong_q':{'shuffle':True}}
    for band in (2,1):
        models=[restore(MODELS/f"all_{band}_{s}.pt") for s in SEEDS]
        winner=cfg[str(band)]['winner']
        for label,args in cases.items():
            size=8192 if label in ('main','known') else 2048
            data=dataset(size,EVAL_SEED+band,DEV,direction=band,**args)
            vals,gs=[],[]
            for seed,md in zip(SEEDS,models):
                ls,g,_,_=metrics(data,md)
                vals.append(ls)
                gs.append(g)
                if label=='main':
                    for key,x in ls.items():
                        lo,ind,br=group_stats(x)
                        perseed.append(dict(band=band,seed=seed,method=key,lock=lo,ind=ind,
                             balanced=.5*(lo+ind),broken=br,
                             relative_to_winner=(x[:2].mean()/ls[winner][:2].mean()).item()))
            s=summary(vals,gs,winner,band,label)
            for r in s:
                r['freq_mae']=(data['pitch']-data['truth']).abs().mean().item()
            rows+=s
            if label in ('main','short','long'):
                curves+=frontier(data,models,band,label)
            if label=='main':
                for budget in BUDGETS:
                    res=[metrics(data,md,budget) for md in models]
                    budgetrows+=summary([v[0] for v in res],[v[1] for v in res],winner,band,str(budget))
            r=next(a for a in s if a['method']=='risk')
            print(band,label,winner,'risk',round(r['balanced'],5),'gain%',round(100*(1-r['vs_winner']),2),
                  'ind',round(r['ind_ratio'],4),'break',round(r['break_ratio'],4),flush=True)
        # Observed loss of lock before the gap / observed relock. Use only
        # the first group: "change" overrides both group flags in the simulator.
        for transition in ['unlock','relock']:
            for duration in [0,1,4,8,16]:
                data=dataset(2048,992007+band,DEV,direction=band,change=(transition,duration))
                both=[metrics(data,md) for md in models]
                for key in ['off','fixed','six','poly','slow','risk']:
                    x=extract([v[0] for v in both],key)[:,0].mean(0)
                    base=extract([v[0] for v in both],'off')[:,0].mean(0)
                    a=extract([v[1] for v in both],key)[:,:2048].mean()
                    r,l,u=ratio([x],[base])
                    stress.append(dict(band=band,change=transition,cycles=duration,method=key,
                                       mse=x.mean().item(),gate=a.item(),ratio=r,lo=l,hi=u))
        savecsv('metrics.csv',rows)
        savecsv('seeds.csv',perseed)
        savecsv('budget.csv',budgetrows)
        savecsv('frontier.csv',curves)
        savecsv('transitions.csv',stress)


if __name__=='__main__':run()
