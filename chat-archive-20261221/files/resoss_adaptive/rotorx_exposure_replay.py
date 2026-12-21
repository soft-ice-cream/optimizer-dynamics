"""Rebuild selected training scores from the seed and CSV only."""
from rotorx_exposure_study import *

def replay():
    fixed=((1024,2,0,7),(4096,3,11,15),(1024,4,8,4),(4096,4,13,46))
    want={sample_seed(*v):v for v in fixed}
    f=OUT/'rotorx_exposure_scores.csv'
    with f.open(encoding='utf8')as stream:
        archive={int(v['seed']):v for v in csv.DictReader(stream)if int(v['seed'])in want}
    with (OUT/'rotorx_exposure_init_scores.csv').open(encoding='utf8')as stream:
        init={int(v['seed']):v for v in csv.DictReader(stream)if int(v['seed'])in want}
    if set(want)!=set(archive)or set(want)!=set(init):raise ArithmeticError('coverage')
    out=[]
    for seed,args in want.items():
        for independent in (False,True):
            x=evaluate(*args,independent=independent)
            saved=archive[seed]
            if set(x)!=set(saved):raise ArithmeticError('missing outputs')
            fields=list(x)[9:]
            if independent:
                saved={**{k:v for k,v in saved.items()if not k.startswith('net_')},**init[seed]}
                fields=[k for k in fields if k in saved]
            err=max(abs(x[k]-float(saved[k]))for k in fields)
            rel=max(abs(x[k]-float(saved[k]))/(1.e-9+abs(float(saved[k])))for k in fields)
            out.append(dict(seed=seed,init_seed=seed+INIT_OFFSET*independent,n=x['n'],m=x['m'],
                            case=x['case'],count=len(fields),error=err,relative=rel))
            print(out[-1],flush=True)
            if err>1.e-8 or rel>1.e-5:raise ArithmeticError('resimulation')
    write('exposure_replay',out)
if __name__=='__main__':replay()
