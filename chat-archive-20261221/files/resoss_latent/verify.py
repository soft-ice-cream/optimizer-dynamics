"""Recompute primary contrasts from per-run CSVs without importing their producers."""
from pathlib import Path
import csv,math
import numpy as np
from scipy.stats import ttest_rel,t,binom
from collections import Counter
P=Path(__file__).resolve().parent/'results'
def rows(name):
    with (P/(name+'.csv')).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def readall(name,m=4):
    return [r for i in range(m)for r in rows(name+'_part'+str(i))]
def key(src,*cols):
    out={tuple(x[c]for c in cols):x for x in src}
    assert len(src)==len(out)
    return out
def approx(x,y):
    assert np.isclose(float(x),float(y),atol=1e-13,rtol=1e-9),(x,y)
def adjust(q):
    order=np.argsort(q)
    result=np.empty(len(q))
    result[order]=np.minimum(1,np.maximum.accumulate(np.asarray(q)[order]*np.arange(len(q),0,-1)))
    return result
def verify(second):
    data=readall('adapt' if second else 'runs')
    src=key(data,'case','r','n','lag','name')
    c=rows('adapt_main' if second else 'primary')
    assert len(c)==(48 if second else 32)
    key(c,*(['method'] if second else []),'compare','lag','n')
    cases=['none','single','double'] if second else ['one']
    n=24 if second else 20
    pt=[];ps=[]
    for z in c:
        def xs(name):
            return np.array([np.mean([float(src[(g,str(i),z['n'],z['lag'],name)]['mse'])
                                       for g in cases])for i in range(n)])
        v=xs(z.get('method','flow'));u=xs(z['compare']);d=u-v
        for col,val in [('first',v.mean()),('other',u.mean()),('gain',d.mean()),
                        ('wins',sum(d>0)),('loss',sum(d<0))]:approx(z[col],val)
        half=t.isf(.025,n-1)*np.std(d,ddof=1)/math.sqrt(n)
        approx(z['low'],d.mean()-half);approx(z['high'],d.mean()+half)
        pt.append(1. if not np.any(d) else ttest_rel(u,v).pvalue)
        ps.append(min(1.,2*binom.cdf(min(sum(d>0),sum(d<0)),sum(d!=0),.5)))
    for h,p,s in zip(c,adjust(pt),adjust(ps)):
        approx(h['adj_p'],p);approx(h['adj_sign'],s)
        direction=np.sign(float(h['gain']))
        agree=direction==np.sign(int(h['wins'])-int(h['loss']))
        assert int(h['pass_both'])==(int(direction)if agree and max(p,s)<.05 else 0)
    print('second'if second else 'first',len(src),Counter(x['pass_both']for x in c))
def checkmeans(name,count,group,fields,outname=None):
    raw=readall(name,count)
    key(raw,*group,'r')
    n=24 if name=='adapt'else 20
    table=rows(outname or name+'_means')
    valid=table if name!='adapt'else [dict(x,case=x['group'])for x in table if x['group']!='pooled']
    for z in valid:
        q=[x for x in raw if all(z[k]==x[k]for k in group)]
        assert set(int(x['r']) for x in q)==set(range(n))
        for k in fields or [z['metric']]:
            values=np.array([float(x[k])for x in q])
            approx(z[k if fields else 'mean'],values.mean())
            if not fields:
                h=t.ppf(.975,n-1)*values.std(ddof=1)/math.sqrt(n)
                approx(z['low'],values.mean()-h);approx(z['high'],values.mean()+h)
    print(name,len(raw),len(valid))
if __name__=='__main__':
    for flag in [False,True]:verify(flag)
    for name in ['runs','net','adapt']:
        checkmeans(name,5 if name=='net'else 4,['case','n','lag','name'],['mse'],
                   'ridge_means'if name=='runs'else None)
    for name in ['restart_32','restart_64','compose','many']:
        checkmeans(name,4,['case','lag','keep']if 'restart'in name else ['case','keep'],[])
    assert all(int(x['warn'])==0 for x in readall('net',5))
    plans=readall('design')
    assert len(set(int(x['seed'])for x in plans))==len(plans)==96
    print('PASS')
