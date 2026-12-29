"""Offline checks and stop-1 tables. No optimizer execution."""
import argparse,csv,json,math,statistics as stats,subprocess,sys
from itertools import product
from pathlib import Path
import numpy as np
from . import runner as r
from .scoring import endpoint,summarize,wins
from .preserve import OUT,HERE,ROOT,check,sha
from torch import load

SEEDS=(7501,7502)
LRS=(.001,.003)
GROUPS=r.GROUPS
METHODS=r.METHODS
COLD,WARM,RAD,PROTO=METHODS

def same(x,y):
    assert math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-14),(x,y)

def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def audit(key,rec,stamp):
    seed,lr,method=key
    assert (rec['seed'],rec['eta_max'],rec['method'])==key and rec['stamp']==stamp
    assert rec['micro']==[8,25] and rec['tf32']=={'matmul_allow_tf32':False,'cudnn_allow_tf32':False}
    assert rec['dtype']=='float32' and list(rec['group_sizes'].values())==[12672,9408,1778688,3550464,11530]
    assert rec['config']==(dict(nu_star=.3,r_star=.006,lambda_step=.05,u_min=.0001) if method==PROTO else None)
    n=rec['steps']
    assert len(rec['trajectory'])==n and (n==6750 or rec['diverged'] and rec['failure_step']==n+1)
    assert len(rec['epochs'])==n//225
    assert [v['step'] for v in rec['val']]==[t for t in r.CHECKS if t<=n]
    for v in rec['val']:
        assert math.isfinite(v['ce']) and v['ce']>=0 and 0<=v['acc']<=1
        same(v['acc']*5000,round(v['acc']*5000))
    last=0
    prev_r=prev_eta=bar=0.
    count=0
    for t,row in enumerate(rec['trajectory'],1):
        assert t==row['step'] and math.isfinite(row['loss'])
        for col in ['chi','c','r_raw']:
            assert tuple(row[col])==GROUPS and all(math.isfinite(x) for x in row[col].values())
        assert min(row['r_raw'].values())>=0 and min(row['chi'].values())>=0
        k=(1-.999**t)/.001
        same(row['kappa'],k)
        chi=max(row['chi'].values())
        assert chi<=k*(1+1e-5) and max(map(abs,row['c'].values()))<=1+1e-10
        maximum=max(row['r_raw'].values())
        if t==1:
            assert all(x==0 for x in row['c'].values())
            assert row['r_raw']['norm_head']<=lr*math.sqrt(11530/4800)*1.00001
            if lr==.003: assert .10<row['r_raw']['embed_tokens']<.25
        base=lr if t<=225 else lr*.5*(1+math.cos(math.pi*(t-226)/6525))
        same(base,row['eta_base'])
        same(row['K_prev'],bar)
        trust=.006/(maximum+1.e-12)
        curv=.3/(base*bar+1.e-12) if bar else 1.
        same(trust,row['u_trust'])
        same(curv,row['u_curv'])
        if method==PROTO: u=max(.0001,min(1.,trust,curv))
        elif method==WARM: u=min(1.,t/225)
        elif method==COLD: u=1.
        elif t<=5: u=None
        else:
            rho=1999-2*t*.999**t/(1-.999**t)
            u=math.sqrt((rho-4)*(rho-2)*1999/(1995*1997*rho))
        if u is None: assert row['u_applied'] is None
        else: same(row['u_applied'],u)
        assert row['unrectified']==(u is None)
        eff=base*(1 if u is None else u)
        same(row['eta_eff'],eff)
        same(row['decay_lr'],base if method==RAD else eff)
        why=['startup'] if t<=32 else [a for a,test in [
             ('periodic',(t-32)%20==0),('jump',base>1.15*prev_eta),
             ('chi',chi>4.),('r',maximum>1.5*prev_r)] if test]
        prev_eta,prev_r=base,maximum
        p=row['probe']
        assert (p is not None)==(count<500 and bool(why) and eff>1e-10)
        if p is not None:
            assert p['reasons']==why and p['B1']>=0
            same(p['L_before'],row['loss'])
            same(p['R2'],p['L_after']-p['L_before']-p['delta_L1'])
            same(p['E1'],max(abs(p['delta_L1']),.25*p['B1'],1e-12))
            same(p['nu_tilde'],p['R2']/p['E1'])
            inst=min(5,max(0,p['nu_tilde']))/eff
            same(p['K'],inst)
            alpha=1 if t==1 else (.5 if inst>bar else 1-.95**(t-last))
            bar=(1-alpha)*bar+alpha*inst
            count+=1
            last=t
        same(row['K_bar'],bar)
        assert row['nprobe']==count
    cp=''
    if method in (COLD,WARM) and n>=32:
        path=r.CHECKPOINTS/(r.tag(*key)+'.pt')
        obj=load(path,weights_only=True,map_location='cpu')
        assert obj['stamp']==stamp and obj['step']==32
        assert sha_array(obj['permutation'])==rec['epochs'][0]['indices_sha256'] if rec['epochs'] else True
        for col in ('theta','m','v'):
            assert obj['state'][col].numel()==sum(rec['group_sizes'].values())
            assert np.isfinite(obj['state'][col].numpy()).all()
        cp=sha(path)
    return dict(seed=seed,lr=lr,method=method,steps=n,epochs=len(rec['epochs']),probes=count,
                last_probe=last,sec=rec['runtime_s'],diverged=rec['diverged'],checkpoint_sha256=cp)

def sha_array(a):
    import hashlib
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()

def qrow(key,period,group,metric,values):
    q=np.quantile(values,[0,.05,.5,.95,1]) if len(values) else ['']*5
    return dict(**key,period=period,group=group,metric=metric,n=len(values),minimum=q[0],p05=q[1],median=q[2],p95=q[3],maximum=q[4])

PERIODS={'full':(1,6750),'startup':(1,225),'middle':(226,2250),'plateau':(676,2250),'tail':(2251,6750)}
def describe(key,rec,distributions,ctrl,probes):
    s,l,m=key
    meta=dict(seed=s,lr=l,method=m)
    for a in rec['trajectory']:
        p=a['probe']
        if p:
            probes.append(dict(**meta,step=a['step'],eta_eff=a['eta_eff'],u=a['u_applied'],K_prev=a['K_prev'],
                               K_bar=a['K_bar'],**(p|dict(reasons='+'.join(p['reasons'])))))
    for period,(start,end) in PERIODS.items():
        rows=rec['trajectory'][start-1:end]
        if not rows: continue
        for g in GROUPS:
            for col in ('r_raw','chi','c'):
                distributions.append(qrow(meta,period,g,col,[a[col][g] for a in rows]))
        for col in ('K_bar','u_applied','eta_eff','loss'):
            distributions.append(qrow(meta,period,'global',col,[a[col] for a in rows if a[col] is not None]))
        samples=[a['probe'] for a in rows if a['probe']]
        for col in ('nu_tilde','K','R2','B1','E1','delta_L1','L_before','L_after'):
            distributions.append(qrow(meta,period,'global',col,[p[col] for p in samples]))
        def rate(seq):
            return sum(seq)/len(seq) if seq else ''
        periodic=[a['probe'] for a in rows if a['probe'] and (a['step']<=32 or (a['step']-32)%20==0)]
        ctrl.append(dict(**meta,period=period,n=len(rows),nprobe=len(samples),regular=len(periodic),
            frac_high=rate([p['nu_tilde']>.5 for p in samples]),frac_high_regular=rate([p['nu_tilde']>.5 for p in periodic]),
            frac_B1=rate([p['E1']==.25*p['B1'] for p in samples]),
            avg_gain=stats.mean([a['u_applied'] for a in rows if a['u_applied'] is not None]),
            avg_eta_eff=stats.mean(a['eta_eff'] for a in rows),
            trust_fraction=rate([a['u_trust']<1 and a['u_trust']<=a['u_curv'] for a in rows]) if m==PROTO else '',
            curv_fraction=rate([a['u_curv']<1 and a['u_curv']<a['u_trust'] for a in rows]) if m==PROTO else ''))

def gather(partial=False):
    stamp=r.stamp()
    tests=json.loads((OUT/'tests.json').read_bytes())
    assert tests['stamp']==stamp and len(tests['passed'])==6
    runs={}
    audit_rows=[]
    tables,ctrl,probes,metrics=[],[],[],[]
    for key in r.GRID:
        path=r.FIT/(r.tag(*key)+'.json')
        if partial and not path.exists(): continue
        rec=json.loads(path.read_bytes())
        ar=audit(key,rec,stamp)
        ar.update(file=path.name,sha256=sha(path))
        audit_rows.append(ar)
        print(key,ar['steps'],ar['probes'],ar['last_probe'],endpoint(rec),flush=True)
        runs[key]=rec
        if partial: continue
        describe(key,rec,tables,ctrl,probes)
        for x in rec['val']:
            metrics.append(dict(seed=key[0],lr=key[1],method=key[2],step=x['step'],ce=x['ce'],acc_pct=100*x['acc'],capped=False))
        if rec['diverged']:
            ce,acc,_=endpoint(rec)
            metrics.append(dict(seed=key[0],lr=key[1],method=key[2],step=6750,ce=ce,acc_pct=100*acc,capped=True))
    for seed in SEEDS:
        traces=[v for k,v in runs.items() if k[0]==seed]
        for t in range(30):
            pairs={(v['epochs'][t]['indices_sha256'],v['epochs'][t]['rng_sha256']) for v in traces if len(v['epochs'])>t}
            assert len(pairs)<=1
    if partial: return
    assert len(runs)==16 and len(list(r.FIT.glob('*.json')))==16
    assert not (HERE/'frozen_config.json').exists()
    summaries=[]
    for lr,method in product(LRS,METHODS):
        group=[runs[s,lr,method] for s in SEEDS]
        summaries.append(dict(lr=lr,method=method,**summarize(group)))
        for t in r.CHECKS:
            rows=[v for v in metrics if v['lr']==lr and v['method']==method and v['step']==t and v['seed'] in SEEDS]
            if len(rows)==2:
                metrics.append(dict(seed='mean',lr=lr,method=method,step=t,ce=stats.mean(x['ce'] for x in rows),
                     acc_pct=stats.mean(x['acc_pct'] for x in rows),capped=any(x['capped'] for x in rows)))
    pairs=[]
    for s,l,ref in product(SEEDS,LRS,METHODS[:3]):
        a,b=runs[s,l,PROTO],runs[s,l,ref]
        ca,aa,_=endpoint(a)
        cb,ab,_=endpoint(b)
        pairs.append(dict(seed=s,lr=l,baseline=ref,delta_ce=ca-cb,delta_acc_pp=100*(aa-ab),win_ce=int(wins(a,b))))
    write('manifest',audit_rows)
    write('milestones',metrics)
    write('endpoints',summaries)
    write('paired',pairs)
    write('state_distributions',tables)
    write('control',ctrl)
    write('probes',probes)
    return runs,audit_rows,metrics,ctrl,pairs,tests

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial-check',action='store_true')
    args=parser.parse_args()
    if args.partial_check:
        gather(True)
    else:
        from .write_stop1 import report
        results=gather()
        hist=subprocess.run([sys.executable,'-B','-m','phase5.verify','--check'],cwd=ROOT,
                             capture_output=True,text=True,check=True)
        n=check()
        report(*results,protected=n,history=hist.stdout.strip().splitlines()[-1])

