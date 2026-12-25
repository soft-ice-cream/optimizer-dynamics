"""Independent CPU analysis. Standard library only. Run with python -B phase1/audit.py."""
from pathlib import Path
from statistics import mean,stdev
import argparse
import csv
import hashlib
import itertools
import json
import math
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent if (BASE.parent/'train.py').exists() else BASE
SEEDS=(4101,4102,4103,5101,5102,5103)
STATES=[''.join(i) for i in itertools.product('WP',repeat=3)]
ARMS=STATES+['cold','swap','first','both','short','radam','relative','spectral']
TIMES=[32]+list(range(225,6751,225))
HORIZONS=[225,675,6750]
EXPECTED={'train':'3a6bb5448b1acc5e3cff837332fb331939b2739ae627ed4bc37becd3e1b4b1a0',
          'engine':'8efc62aa592cba38712bd2533e438f53439210adddc1b35308619a58a2339141'}

def check(x,*reason):
    if not x:
        raise ValueError(str(reason))

def finite(tree):
    if isinstance(tree,dict):
        for value in tree.values():
            finite(value)
    elif isinstance(tree,list):
        for value in tree:
            finite(value)
    elif isinstance(tree,float):
        check(math.isfinite(tree),'nonfinite result')

def parse(path,seed):
    item=json.loads(path.read_bytes())
    finite(item)
    check(item['seed']==seed and all(item['metadata'][k]==v for k,v in EXPECTED.items()),'seed or code',seed)
    check(set(item['runs'])==set(ARMS) and set(item['pred'])==set(STATES),'missing arms',seed)
    hist={}
    for a in ARMS:
        v=item['runs'][a]
        check(v['seed']==seed and v['arm']==a and 'failed' not in v,seed,a,v.get('failed'))
        check([x[0] for x in v['history']]==TIMES,seed,a,'time')
        hist[a]={t:(ce,acc,s) for t,ce,acc,s in v['history']}
        prev=0
        for t,(ce,acc,s) in hist[a].items():
            check(ce>0 and 0<=acc<=1 and abs(5000*acc-round(5000*acc))<.001 and s>prev,seed,a,t)
            prev=s
        if a in ('relative','spectral'):
            check(all(0<c<=1 for c in v['clip_fraction']),seed,a,'clip')
        else:
            check(v['clip_fraction'] is None,seed,a)
    for a,p in item['pred'].items():
        check(abs(p['ce0']+p['A']-p['M'])<1e-9 and p['D']>=-1e-12 and abs(p['score']-p['M']-p['D'])<1e-9,seed,a,'split')
        check(p['rel']>0,seed,a,'relative displacement')
    for x in 'WP':
        v=item['prefix'][x]
        check(len(v['ac'])==16 and len(v['ce'])==33 and all(abs(u)<=1 for u in v['ac']),seed,x,'prefix')
        subset=[k for k in STATES if k[0]==x]
        for seq in [[hist[k][32][j] for k in subset] for j in (0,1)]+[[item['pred'][k]['ce0'] for k in subset]]:
            check(max(seq)-min(seq)<1e-5,seed,x,'not same function',seq)
    return item,hist

def contrast(vals,idx):
    return (mean(v for a,v in vals.items() if a[idx]=='P')-
            mean(v for a,v in vals.items() if a[idx]=='W'))

def factorial(seed,t,h,metric):
    v={a:h[a][t][metric] for a in STATES}
    rows=[]
    for r in range(1,4):
        for indices in itertools.combinations(range(3),r):
            name='*'.join(('theta','m','v')[i] for i in indices)
            signed=sum(y*math.prod(1 if a[i]=='P' else -1 for i in indices) for a,y in v.items())
            # Mean finite difference over all settings of the other factors.
            val=signed/(2**(3-r))
            if r==1:
                check(abs(val-contrast(v,indices[0]))<1e-9,seed,t,name)
            rows.append(dict(seed=seed,t=t,metric=['ce','acc'][metric],term=name,effect=val))
    check(abs(sum(b['effect'] for b in rows[:3])+rows[-1]['effect']/4-v['PPP']+v['WWW'])<1e-8,seed,t)
    rows.append(dict(seed=seed,t=t,metric=['ce','acc'][metric],term='PPP-WWW',effect=v['PPP']-v['WWW']))
    return rows

def decide(seed,x,t,pred,h):
    states=[a for a in STATES if a[0]==x]
    loss={a:h[a][t][0] for a in states}
    best=min(loss.values())
    def pick(key):
        return min(states,key=lambda a:(pred[a][key],a!=x*3,a))
    methods={k:pick(k) for k in ('score','M','rel')}
    methods.update(keep=x*3,WW=x+'WW')
    rows=[]
    for k,a in methods.items():
        concord=None
        if k in ('score','M','rel'):
            pairs=[(pred[i][k]-pred[j][k])*(loss[i]-loss[j]) for i,j in itertools.combinations(states,2)]
            concord=mean([1. if v>0 else 0. if v<0 else .5 for v in pairs])
        rows.append(dict(seed=seed,theta=x,t=t,method=k,pick=a,regret=loss[a]-best,ce=loss[a],
                         span=max(loss.values())-best,concord=concord))
    return rows

def hitting(seed,a,h):
    out=dict(seed=seed,arm=a)
    for pct in (60,70):
        hits=[t for t in TIMES if t!=32 and h[a][t][1]+1e-7>=pct/100]
        out['epoch'+str(pct)]=hits[0]//225 if hits else None
        out['seconds'+str(pct)]=h[a][hits[0]][2] if hits else None
    return out

def save(folder,name,rows):
    with (folder/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=BASE/'summary')
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=ap.parse_args()
    seeds=args.seeds
    check(len(seeds)==len(set(seeds)) and all(s in SEEDS for s in seeds),seeds)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    for path,key in [(BASE/'run.py','engine'),(ROOT/'train.py','train')]:
        check(hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==EXPECTED[key],key)
    orig=json.loads((ROOT/'pulse.json').read_bytes())
    legacy={(r['seed'],['WWW','first','PPP','both'][r['arm']],int(t)):(ce,acc)
            for r in orig for t,ce,acc,_ in r['measurements'] if t in (32,225,675)}
    hashes=[]
    allh={}
    facts,choices,hits,trajectory,ac,compare,forecast=[],[],[],[],[],[],[]
    for s in seeds:
        path=BASE/'data'/f'{s}.json'
        item,h=parse(path,s)
        # Hash LF-normalized JSON so the Windows writer and GitHub Linux agree.
        hashes.append({'seed':s,'sha256_lf':hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()})
        allh[s]=h
        for a in ARMS:
            hits.append(hitting(s,a,h))
            for t,(ce,acc,sec) in h[a].items():
                trajectory.append(dict(seed=s,arm=a,t=t,ce=ce,acc=acc,sec=sec,
                                       delta_ce=ce-h['WWW'][t][0],delta_pp=100*(acc-h['WWW'][t][1])))
                if (s,a,t) in legacy:
                    c,b=legacy[s,a,t]
                    compare.append(dict(seed=s,arm=a,t=t,delta_ce=ce-c,delta_pp=100*(acc-b)))
        for a,p in item['pred'].items():
            forecast.append(dict(seed=s,state=a,**p))
        for x in 'WP':
            for i,r in enumerate(item['prefix'][x]['ac']):
                ac.append(dict(seed=s,theta=x,lag=i+1,ac=r))
        for t in HORIZONS:
            for j in (0,1):
                facts.extend(factorial(s,t,h,j))
            for x in 'WP':
                choices.extend(decide(s,x,t,item['pred'],h))
    for name,rows in [('hashes',hashes),('trajectory',trajectory),('factorial',facts),('decisions',choices),
                      ('hitting',hits),('prefix_ac',ac),('forecast',forecast),('replay',compare)]:
        if rows:
            save(out,name+'.csv',rows)
    if compare:
        print('Maximum absolute replay accuracy deviation (pp)',round(max(abs(r['delta_pp']) for r in compare),5))
    print('Seeds',seeds,'runs',len(seeds)*len(ARMS))
    overview=[]
    for a in ARMS:
        ae=[r for r in hits if r['arm']==a]
        avg={}
        for t in [225,675,6750]:
            rows=[r for r in trajectory if r['arm']==a and r['t']==t]
            d=[r['delta_pp'] for r in rows]
            avg['acc'+str(t)]=100*mean(r['acc'] for r in rows)
            avg['pp'+str(t)]=mean(d)
            avg['ce'+str(t)]=mean(r['ce'] for r in rows)
            avg['sd_pp'+str(t)]=stdev(d) if len(d)>1 else None
            avg['wins'+str(t)]=sum(x>0 for x in d)
            avg['seconds'+str(t)]=mean(r['sec'] for r in rows)
        for pct in ['60','70']:
            reached=[r for r in ae if r['epoch'+pct] is not None]
            avg['count'+pct]=len(reached)
            for k in ['epoch','seconds']:
                avg[k+pct]=mean(r[k+pct] for r in reached) if reached else None
        overview.append(dict(arm=a,**avg))
    save(out,'overview.csv',overview)
    print('arm   d3(pp) acc30(%) d30(pp) CE30 secs30 | hit60 n epoch | hit70 n epoch')
    for r in overview:
        print('%9s %+6.2f %6.2f %+6.2f %.4f %.1f'%(r['arm'],r['pp675'],r['acc6750'],r['pp6750'],r['ce6750'],r['seconds6750']),
              *[v for k in ['60','70'] for v in [r['count'+k],round(r['epoch'+k],2) if r['count'+k] else '-']])
    for t in HORIZONS:
        print('t',t,'mean CE contrasts', {a:round(mean(r['effect'] for r in facts if r['term']==a and r['t']==t and r['metric']=='ce'),7)
                          for a in ['theta','m','v','theta*m','theta*v','m*v','theta*m*v','PPP-WWW']})
    decisions=[]
    for group in ['all','old','new']:
        for t in HORIZONS:
            rows=[r for r in choices if r['t']==t and (group=='all' or ('new' if r['seed']>=5000 else 'old')==group)]
            if not rows:
                continue
            d={}
            for k in ['score','M','rel','keep','WW']:
                u=[x for x in rows if x['method']==k]
                d[k]=mean(x['regret'] for x in u)
                if k in ('score','M','rel'):
                    d[k+'_concord']=mean(x['concord'] for x in u)
            pairs={(r['seed'],r['theta']):{} for r in rows}
            for r in rows:
                pairs[r['seed'],r['theta']][r['method']]=r['pick']
            d['switches']=sum(x['score']!=x['M'] for x in pairs.values())
            d['mean_span']=mean(x['span'] for x in rows)
            decisions.append(dict(group=group,t=t,sets=len(pairs),**d))
            print(group,t,'regret score M rel keep WW',*[round(d[k],7) for k in ['score','M','rel','keep','WW']],'switches',d['switches'],'/',len(pairs))
    save(out,'decision_summary.csv',decisions)

if __name__=='__main__':
    main()
