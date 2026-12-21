"""Train variants on exactly the same fit/dev data with equal budgets and seeds."""
from train import *
from interventions import intervene,VARIANTS
def batch(ds,variant,phys):
    d=intervene(get_features(ds,'proj'),variant)
    w=weights(ds['ids'],ds['note']) if not phys else np.ones(len(ds['ids']),np.float32)
    return {k:tensor(v) for k,v in d.items()},tensor(target(ds)),tensor(w)
def run_cut(variant,seeds,phys,resume):
    label=('phys_' if phys else '')+variant+'_'
    if phys:
        from physics.generate import read_phys
        tr,dev=(batch(read_phys(tag),variant,True) for tag in ('train','dev'))
    else:tr,dev=(batch(read(tag),variant,False) for tag in ('fit2','dev2'))
    print(label,len(tr[1]),len(dev[1]),flush=True)
    kind='self' if variant=='noref' else 'proj'
    for seed in seeds:
        if resume and (WEIGHTS/f'{label}{kind}_{seed}.json').exists():continue
        fit(kind,seed,tr,dev,width=64,epochs=(40 if phys else 60),save=True,prefix=label)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('variants',nargs='+',choices=VARIANTS)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--physics',action='store_true')
    a=p.parse_args()
    for v in a.variants:run_cut(v,a.seeds,a.physics,a.resume)
