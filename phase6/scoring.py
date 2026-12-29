"""Scoring shared by the hard tests and the stop-1 report."""
import math
from statistics import mean,median

def endpoint(rec):
    finite=[x for x in rec['val'] if math.isfinite(x['ce']) and math.isfinite(x['acc'])]
    if rec['diverged'] or len(finite)!=len(rec['val']):
        return max(math.log(10),finite[-1]['ce'] if finite else 0.),.10,False
    assert finite[-1]['step']==6750
    return finite[-1]['ce'],finite[-1]['acc'],True

def summarize(records):
    scores=[endpoint(r) for r in records]
    ce,acc,live=zip(*scores)
    return dict(n=len(scores),survived=sum(live),mean_ce=mean(ce),median_ce=median(ce),mean_acc=mean(acc))

def wins(a,b):
    ca,_,sa=endpoint(a)
    cb,_,sb=endpoint(b)
    return sa and (not sb or ca<cb)

