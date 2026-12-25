"""Recompute the exact scalar separation bound and image-specific residual."""
from pathlib import Path
from audit import BASE,save
import json
import math
import argparse

def fit(values):
    prod=math.prod(values.values())
    a={i:math.sqrt(values[i+'W']*values[i+'P']) for i in 'WP'}
    b={j:math.sqrt(values['W'+j]*values['P'+j])/prod**.25 for j in 'WP'}
    c=values['WW']*values['PP']/(values['PW']*values['WP'])
    err=max(max(c,1/c)**.25,1.)
    attained=max(abs(math.log(y/(a[k[0]]*b[k[1]]))) for k,y in values.items())
    assert math.isclose(math.exp(attained),err,abs_tol=1.e-10)
    return c,err

def recalc():
    records=[]
    for name in ['response','specific']:
        raw=json.loads((BASE/(name+'.json')).read_bytes())
        for s,m in raw.items():
            for h in (1.,.25):
                table={k[:2]:d for k,d in m.items() if k.endswith('_'+str(h))}
                for col in 'WP':
                    assert table['P'+col]['input_var']==table['W'+col]['input_var']
                for k,d in table.items():
                    assert math.isclose(d['gain'],d['V']/d['input_var'])
                    if name=='specific':
                        assert math.isclose(d['common']+d['specific'],d['V'])
                metrics=['V','gain','D'] if name=='response' else ['V','gain','common','specific']
                for metric in metrics:
                    v={k:d[metric] for k,d in table.items()}
                    c,e=fit(v)
                    if metric=='gain':
                        assert math.isclose(records[-1]['cross'],c)
                    records.append(dict(seed=s,h=h,metric=metric,cross=c,factor=e,**v))
                    if h==1. and metric in ('V','specific'):
                        print(s,metric,'cross %.4f, best worst factor %.4f'%(c,e))
                if name=='specific' and h==1.:
                    print('common fractions', {k:round(d['common']/d['V'],4) for k,d in table.items()})
    assert len(records)==42
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path)
    dest=p.parse_args().output
    rows=recalc()
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        save(dest,'interaction.csv',rows)
