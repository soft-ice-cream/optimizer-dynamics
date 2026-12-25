"""Exploratory only. May be run on partial data. Never pool unpaired contrasts."""
import json
import math
from statistics import mean
from audit import BASE,SEEDS,STATES,TIMES,save

def gap(h,t):
    # Worst W receiver versus best P receiver, all four optimizer memories allowed.
    w=[h[k][t] for k in STATES if k.startswith('W')]
    p=[h[k][t] for k in STATES if k.startswith('P')]
    return min(v[0] for v in p)-max(v[0] for v in w),100*(min(v[1] for v in w)-max(v[1] for v in p))

def work(files,output=None):
    curves,probes,reversals=[],[],[]
    for f in files:
        a=json.loads(f.read_bytes())
        s=a['seed']
        h={k:{t:(ce,acc) for t,ce,acc,sec in r['history']} for k,r in a['runs'].items() if 'failed' not in r}
        if set(STATES)<=set(h):
            sep=[dict(seed=s,t=t,gap_ce=gap(h,t)[0],gap_pp=gap(h,t)[1]) for t in TIMES]
            curves.extend(sep)
            print(s,'min @ epochs, final gap pp',round(min(x['gap_pp'] for x in sep[1:]),4),round(sep[-1]['gap_pp'],4))
        if {'first','both'}<=set(h):
            for t in TIMES:
                df=lambda i:h['first'][t][i]-h['both'][t][i]
                reversals.append(dict(seed=s,t=t,ce_first_minus_both=df(0),pp_first_minus_both=df(1)*100))
        for x in 'WP':
            p={k:v for k,v in a['pred'].items() if k[0]==x}
            def pick(what):
                return min(p,key=lambda k:(p[k][what],k!=x*3,k))
            i,j=pick('M'),pick('score')
            threshold=min(((v['M']-p[i]['M'])/(p[i]['D']-v['D']) for v in p.values() if v['D']<p[i]['D']),default=math.inf)
            if threshold>1:assert i==j
            if threshold<1:assert i!=j
            rho1,rho2=a['prefix'][x]['ac'][:2]
            spread=(1+rho2)/2-rho1*rho1
            assert spread>=-1e-7
            gain=h[i][225][0]-h[j][225][0] if i in h and j in h else None
            probes.append(dict(seed=s,theta=x,mean_pick=i,score_pick=j,kappa=threshold,gain225=gain,spread=spread,
                               **{k:mean(v[k] for v in p.values()) for k in ['A','D','rel']}))
        print(s,'arms',len(h),'D(W)/D(P)',round(probes[-2]['D']/probes[-1]['D'],3))
    if output is not None:
        output.mkdir(exist_ok=True,parents=True)
        for k,r in [('separation',curves),('response_summary',probes),('first_both',reversals)]:
            if r:save(output,k+'.csv',r)
    return curves,probes,reversals

def transfer(path,out=None):
    records=[]
    for seed,b in json.loads(path.read_bytes()).items():
        for h in [1.,.25]:
            for label in ('V','D'):
                val=lambda k:b[k+'_'+str(h)][label]
                a=val('PW')/val('WW')
                c=val('PP')/val('WP')
                receiver=math.sqrt(a*c)
                donor=math.sqrt(val('WP')*val('PP')/(val('WW')*val('PW')))
                total=val('PP')/val('WW')
                assert math.isclose(receiver*donor,total,rel_tol=1e-10)
                records.append(dict(seed=seed,h=h,metric=label,receiver_W=a,receiver_P=c,R=receiver,Q=donor,total=total))
                if label=='V':print(seed,h,'receiver ratios, R, Q, total',*[round(x,5) for x in [a,c,receiver,donor,total]])
    if out:save(out,'input_output.csv',records)
    return records

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=type(BASE))
    folder=p.parse_args().output
    work(sorted((BASE/'data').glob('*.json')),folder)
    if (BASE/'response.json').exists():
        transfer(BASE/'response.json',folder)
