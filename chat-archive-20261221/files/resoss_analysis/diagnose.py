"""Frozen-model reanalysis. Run with the original PyTorch environment.
Read resoss_v2, write CSV only alongside this script. No training or tuning.
"""
from pathlib import Path
import sys
import csv
import json
import math
import torch

OUT = Path(__file__).resolve().parent
V2 = OUT.parent / 'resoss_v2'
sys.path.insert(0, str(V2))
from resoss import TAU, SEEDS, features, controls
from signals import sample
from fit import restore, DEV
from evaluate import EVAL_SEED
from sweep import estimate

GAPS = (16, 64, 128)
METHODS = ['off','fixed','six','poly','risk','always']


def write(name, rows):
    with (OUT/name).open('w', encoding='utf8', newline='') as out:
        wr=csv.DictWriter(out, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def read(name):
    with (V2/'results'/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def mean(x):
    return x.double().mean().item()


def ratio(a,b):
    # Lists of independent strata, each a paired comparison across records.
    r=sum(mean(t) for t in a)/sum(mean(t) for t in b)
    v=sum((x-r*y).double().var().item()/len(x) for x,y in zip(a,b))
    se=math.sqrt(v)/sum(mean(t) for t in b)
    return (r,r-1.96*se,r+1.96*se)


def predict(feat, models, names, detailed=False):
    samples=[]
    for co,nets,table,cal in models:
        b,d,g=controls(feat,co,nets,table,names)
        gates={k:v*cal[k][.05]['scale'] for k,v in g.items()}
        estimates={k:b+w*d for k,w in gates.items()}
        if detailed:
            # Only the phase-transport columns of the full ridge candidate,
            # as opposed to the refit of the same-band history.
            tx=feat['full'][:,8:]@co['full'][8:]
            for k in ['six','risk']:
                estimates['p_'+k]=gates[k]*tx
                estimates['g_'+k]=gates[k]
            estimates['g_poly']=gates['poly']
        samples.append(estimates)
    return {k:torch.stack([p[k] for p in samples]) for k in samples[0]}


def auc(x,y):
    # Probability of higher score in the positive group, tied pairs count half.
    s=y.sort().values
    return mean((torch.searchsorted(s,x)+torch.searchsorted(s,x,right=True)).float()/(2*len(s)))


def main_data(band,models):
    records=[]
    for locked in (True,False):
        for index in range(16):
            seed=(EVAL_SEED+band)*10000+int(locked)*1000+index
            x,h,y,br,f=sample(512,seed,DEV,direction=band,locked=locked)
            x2,_,z0,_,_=sample(512,seed,DEV,direction=band,locked=locked,gap=0)
            assert torch.equal(x,x2)
            # Conditional mean for an independent continuation given true
            # boundary phase and frequency. Diagnostic only, never a gate input.
            mu=z0*torch.exp(1j*TAU*band*f*h-.5*band**2*.04**2*h)
            rec=dict(h=h,y=y,br=br,mu=mu)
            for name,known in [('estimated',None),('true',f)]:
                ft=features(x,h,512,band,known=known)
                pred=predict(ft,models,METHODS,True)
                rec[name+'_score']=ft['score']
                for k,p in pred.items(): rec[name+'_'+k]=p.T
            records.append(rec)
    return {k:torch.cat([r[k] for r in records]).cpu() for k in records[0]}


def analyze(band,models,rows,group,angles,quality,decomp,budget):
    data=main_data(band,models)
    h=data['h']
    locked=torch.arange(len(h))<len(h)//2
    for carrier in ['estimated','true']:
        pick=lambda k: data[carrier+'_'+k]
        for duration in (0,*GAPS):
            use=torch.ones_like(locked) if duration==0 else h==duration
            L=use & locked
            I=use & ~locked
            q=pick('score')
            g6=pick('g_six').mean(1)
            gr=pick('g_risk').mean(1)
            if duration==0:
                # Post hoc interpolation: equalize independent-group risk
                # between gates. No changes are made to any deployed model.
                for key in ('six','risk','poly'):
                    base=pick('off').to(torch.complex128)
                    delta=pick(key).to(torch.complex128)-base
                    def quadratic(mask,target):
                        e=base[mask]-data[target][mask,None]
                        v=delta[mask]
                        return mean(e.abs()**2),2*mean((e.conj()*v).real),mean(v.abs()**2)
                    i0,i1,i2=quadratic(I,'y')
                    l0,l1,l2=quadratic(L,'y')
                    b0,b1,b2=quadratic(L,'br')
                    for cost in (.0025,.005,.0075,.01):
                        factor=(-i1+math.sqrt(i1*i1+4*i2*i0*cost))/(2*i2)
                        locked_mse=l0+l1*factor+l2*factor**2
                        budget.append(dict(band=band,carrier=carrier,method=key,cost=cost,
                             factor=factor,max_gate=float(pick('g_'+key).max())*factor,
                             locked=locked_mse,independent=i0*(1+cost),
                             balanced=(locked_mse+i0*(1+cost))/2,broken=b0+b1*factor+b2*factor**2))
            quality.append(dict(band=band,carrier=carrier,h=duration,score_auc=auc(q[L],q[I]),
                score_L=mean(q[L]),score_I=mean(q[I]),gate_corr=torch.corrcoef(torch.stack([g6[use],gr[use]]))[0,1].item(),
                gate6_L=mean(g6[L]),gate6_I=mean(g6[I]),risk_L=mean(gr[L]),risk_I=mean(gr[I])))
            for scenario,mask,target in [('locked',L,'y'),('independent',I,'y'),('break',L,'br')]:
                y=data[target][mask,None]
                mu=data['mu'][mask,None]
                losses={}
                for key in METHODS:
                    p=pick(key)[mask]
                    err=(p-y).abs().square()
                    losses[key]=err.mean(1)
                    # Exact separation of the error to a unit phasor.
                    rad=(p.abs()-1).square()
                    if key in ('off','six','risk','always'):
                        z=dict(band=band,carrier=carrier,h=duration,group=scenario,method=key,n=int(mask.sum()),
                               mse=mean(err),radial=mean(rad),angular_weighted=mean(err-rad),
                               mean_amp=mean(p.abs()),mean_cos=mean((p*y.conj()).real/p.abs().clamp_min(1e-9)))
                        if scenario!='locked':
                            floor=1.-mu.abs().square()
                            z.update(innovation=mean(floor),center_error=mean((p-mu).abs().square()),
                                integrated_mse=mean(floor+(p-mu).abs().square()))
                        else: z.update(innovation='',center_error='',integrated_mse='')
                        decomp.append(z)
                r,lo,hi=ratio([losses['risk']],[losses['off']])
                row=dict(band=band,carrier=carrier,h=duration,group=scenario,n=int(mask.sum()),
                         **{k:mean(v) for k,v in losses.items()},risk_off=r,lo=lo,hi=hi)
                rows.append(row)
                if scenario=='locked': left=losses
                if scenario=='independent':
                    pair=lambda key: [left[key],losses[key]]
                    bal={k:(mean(left[k])+mean(losses[k]))/2 for k in METHODS}
                    r,lo,hi=ratio(pair('risk'),pair('six'))
                    group.append(dict(band=band,carrier=carrier,h=duration,**bal,
                       risk_six=r,lo=lo,hi=hi,
                       six_share=(bal['off']-bal['six'])/(bal['off']-bal['risk'])))
                if carrier=='estimated' and duration==0:
                    # A direct diagnostic intervention. Freeze all decisions and
                    # change only the angle of the cross-frequency contribution.
                    for k in ('six','risk'):
                        p=pick(k)[mask]
                        t=pick('p_'+k)[mask]
                        r=p-y-t
                        u=mean(r.abs().square())
                        v=mean(t.abs().square())
                        c=mean((r.conj()*t).real)*2
                        val=lambda deg: u+v+c*math.cos(math.radians(deg))
                        angles.append(dict(band=band,group=scenario,method=k,baseline=mean(losses['off']),
                             actual=mean(losses[k]),zero_transport=u,offset_pm15=val(15),
                             offset_pm30=val(30),offset_pm60=val(60),uniform_angle=u+v))
            if duration==0:
                tab=next(t for t in read('metrics.csv') if t['condition']==('main' if carrier=='estimated' else 'known')
                         and t['method']=='risk' and int(t['band'])==band)
                assert abs(float(tab['balanced'])-group[-1]['risk'])<1e-6


def drift(band,models,bygap):
    threshold=json.loads((V2/'results/threshold.json').read_text())['threshold']
    for dv in [0.,.0025,-.005,.005]:
        records=[]
        for lock in (True,False):
            for j in range(8):
                x,h,y,_,f=sample(512,615911+band*100+j+20*int(lock),DEV,direction=band,
                                 locked=lock,drift=dv)
                fe,slope=estimate(x[:,:512],threshold)
                row={'h':h,'change':(slope!=0).float()}
                options=[('fixed',None,None),('adapt',fe,slope),
                         ('oracle',f,torch.full_like(f,dv))]
                for option,fc,s in options:
                    ft=features(x,h,512,band,known=fc,sweep=s,controls=False)
                    pred=predict(ft,models,['six','risk','off'])
                    for k,p in pred.items():
                        # Slopes and frequencies given to oracle only.
                        row[option+'_'+k]=(p-y).abs().square().mean(0)
                records.append(row)
        z={k:torch.cat([r[k] for r in records]).cpu() for k in records[0]}
        for duration in (0,*GAPS):
            mask=z['h']>0 if not duration else z['h']==duration
            for name in ('six','risk','off'):
                get=lambda k: [a[mk] for a,mk in zip(z[k+'_'+name].chunk(2),mask.chunk(2))]
                mse=lambda k: sum(mean(a) for a in get(k))/2
                r,lo,hi=ratio(get('adapt'),get('fixed'))
                bygap.append(dict(band=band,drift=dv,h=duration,method=name,n=int(mask.sum()),
                          changed=mean(z['change'][mask]),fixed=mse('fixed'),adapt=mse('adapt'),
                          oracle=mse('oracle'),ratio=r,lo=lo,hi=hi))
                if not duration and name!='off':
                    old=next(a for a in read('conservative.csv') if int(a['band'])==band
                             and float(a['drift'])==dv and a['method']==name)
                    assert abs(float(old['adaptive'])-mse('adapt'))<1e-6


@torch.no_grad()
def run():
    rows,group,angles,quality,decomp,bygap,budget=[],[],[],[],[],[],[]
    for band in [2,1]:
        models=[restore(V2/'models'/f'all_{band}_{s}.pt') for s in SEEDS]
        analyze(band,models,rows,group,angles,quality,decomp,budget)
        print('Matched main averages, band',band)
        drift(band,models,bygap)
        print('Matched drift averages, band',band)
    for k,v in [('subgroups',rows),('balanced',group),('angle',angles),('gate',quality),
                ('error_parts',decomp),('drift_gaps',bygap),('risk_match',budget)]:
        write(k+'.csv',v)


if __name__=='__main__':run()
