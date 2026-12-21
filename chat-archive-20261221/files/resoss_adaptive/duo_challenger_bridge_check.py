"""Small, separate test of measurement-side corrections before or without calibration.

After the first bridge development run we fixed the tempered evidence and
full tangent GLS. Six fresh 2048/4096 train/test folds per frequency. This
diagnostic does not replace the main comparison or its registered order.
"""
from common import *
import duo_challenger_bridge as bc
import duo_challenger_metric as met
import duo_challenger_newton as nt
import duo_challenger_base as base
from duo_plan import K,AMP
import duo_net as net
import duo_physics as ph
import duo_obs as obs
import duo_moments as dm
import duo_precision as dp
from scipy.stats import ttest_1samp
from paired_stats import adjust
def batch(m,s,train=False):
    d=ph.draws(256,K,m,s)
    t=np.random.default_rng(s+1000).uniform(-AMP,AMP,(256,2))
    y,L=ph.labels(d,m,t,fast=True)
    x=obs.features(y,m)
    new=bc.all_forms(y,m,raw=x)['full']
    out=dict(theta=t)
    if train:
        a,f=ph.labels(d,m,t,blind=True)
        z=obs.teacher(d,m,a)
        B=dp.gate(z,z['M'],degree=4)[0]
        out.update(label_local4=dm.correct(t,f['fc'],B,4),label_hard=dm.poly(t/AMP),
                  label_rb=dm.raw_integral(t,L['path'],L['energy']))
    out.update({'y_'+k:v for k,v in x.items()})
    out.update({'new_'+k:v for k,v in new.items()})
    return out
def data(m,s,train=False):
    blocks=[batch(m,s+j,train)for j in range(8 if train else 16)]
    d={k:np.concatenate([v[k]for v in blocks])for k in blocks[0]}
    y={k[2:]:v for k,v in d.items()if k.startswith('y_')}
    alt={k[4:]:v for k,v in d.items()if k.startswith('new_')}
    z={k:v for k,v in d.items()if not k.startswith(('y_','new_'))}
    z['m']=m
    return dict(z,y=bc.clip(y)),dict(z,y=dict(y,**alt))
def run():
    rows=[]
    for u in range(6):
        for m in (3,2,1):
            s=2035000000+m*300000+u*12000
            tr=data(m,s,True)
            te=data(m,s+5000,False)
            for i,mode in enumerate(('old','full')):
                methods=[('C4','local4',.015),('H2','hard',.05),('RB2','rb',.015)]
                cfgs=nt.solve_case(tr[i],2048,methods)
                out=met.linear_score(te[i],{**cfgs,'analytic':None})
                for k,val in out.items():
                    perf=net.metrics(val,te[i]['theta'])
                    rows.append(dict(m=m,u=u,seed=s,key=mode+'_'+k,**perf))
            save('duo_challenger_bridge_runs',rows)
            print(u,m,*[(v['key'],round(float(v['gain']),5))for v in rows[-8:]],flush=True)
    candidates=[('full_analytic','old_analytic'),('full_C4','old_C4'),
        ('full_C4','full_analytic'),('full_C4','full_H2'),('full_C4','full_RB2')]
    diff=[]
    for m in (1,2,3):
        for metric in ('gain','direction','mse'):
            def vals(k):return np.array([v[metric]for v in rows if v['m']==m and v['key']==k])
            for a,b in candidates:
                x=vals(a)-vals(b)
                mu,l,h=ci(x)
                diff.append(dict(m=m,metric=metric,key=a,other=b,primary=int(metric=='gain'),
                                 mean=vals(a).mean(),reference=vals(b).mean(),delta=mu,lo=l,hi=h,
                                 plus=int((x>0).sum()),p=ttest_1samp(x,0.).pvalue,holm=''))
    assert adjust(diff)==15
    save('duo_challenger_bridge_check',diff)
if __name__=='__main__':run()
