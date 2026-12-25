"""Additional CPU-only paired estimation. All uncertainty units are training seeds."""
import itertools
import json
import math
from pathlib import Path
from statistics import mean,stdev
import csv
import sys

from audit import BASE, SEEDS, HORIZONS

def stats(xs):
    """Descriptive t interval for six paired replicates. Small-sample sensitivity via signs."""
    assert len(xs)==6 and all(math.isfinite(x) for x in xs)
    mu=mean(xs)
    half=2.570581835636305*stdev(xs)/math.sqrt(len(xs))
    nz=sum(x!=0 for x in xs)
    positive=sum(x>0 for x in xs)
    k=min(positive,nz-positive)
    p=min(1.,2*sum(math.comb(nz,j) for j in range(k+1))/2**nz)
    return [mu,mu-half,mu+half,p,mean(xs[:3]),mean(xs[3:])]

def report():
    data={s:json.loads((BASE/'data'/f'{s}.json').read_bytes()) for s in SEEDS}
    def val(s,a,t,j):
        return next(r[j] for r in data[s]['runs'][a]['history'] if r[0]==t)
    print('### Paired seed analysis')
    print('Approximate 95% paired t intervals. Exact two-sided sign test excluding ties. Unadjusted exploratory contrasts.')
    print('Positive accuracy differences favor the left arm. Negative CE or regret differences favor it.')
    print('| Contrast | t | mean | lower | upper | sign p | old | new |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    def emit(label,t,v):
        print('|',label,'|',t,'|',' | '.join('%.7g'%x for x in stats(v)),'|')
    for a in ('cold','PPP','first','both','short','swap','radam','spectral','relative'):
        for t in [675,6750]:
            emit(a+' − WWW (pp)',t,[100*(val(s,a,t,2)-val(s,'WWW',t,2)) for s in SEEDS])
        emit(a+' − WWW (CE)',6750,[val(s,a,6750,1)-val(s,'WWW',6750,1) for s in SEEDS])
    choices=list(csv.DictReader((BASE/'summary'/'decisions.csv').open(encoding='utf8')))
    for t in HORIZONS:
        for k in ['M','keep','WW','rel']:
            def paired(s):
                def regret(method):
                    rows=[r for r in choices if int(r['seed'])==s and int(r['t'])==t and r['method']==method]
                    assert len(rows)==2
                    return mean(float(r['regret']) for r in rows)
                return regret('score')-regret(k)
            emit('score − '+k+' (regret)',t,[paired(s) for s in SEEDS])

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    report()
