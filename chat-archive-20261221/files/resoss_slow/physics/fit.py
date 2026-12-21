"""Separate simulation weights. No simulation test-record access."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import *
from physics.generate import read_phys
from baselines import design,train_ridge,apply_ridge
def build_phys(tag,kind):
    ds=read_phys(tag)
    batch={k:tensor(v) for k,v in get_features(ds,kind).items()}
    return batch,tensor(target(ds)),tensor(np.ones(len(ds['ids']),np.float32))
def fit_baselines():
    training=read_phys('train')
    dev=read_phys('dev')
    y=complex_of(target(training)).astype(np.complex128)
    t=complex_of(target(dev)).astype(np.complex128)
    x,_=design(training);d,_=design(dev)
    params={}
    for name in x:
        choices=[]
        for reg in [1e-5,.0001,.001,.01,.1,1.]:
            b=train_ridge(x[name],y,np.ones(len(y)),reg)
            pred=apply_ridge(d[name],b)
            choices.append((float(np.square(abs(pred-t)).mean()),reg,b))
        score,reg,b=min(choices,key=lambda v:v[0])
        params[name]=b
        print(name,round(score,5),reg,flush=True)
    np.savez_compressed(WEIGHTS/'phys_ridge.npz',**params)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kinds',nargs='+')
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not args.resume or not (WEIGHTS/'phys_ridge.npz').exists():fit_baselines()
    data_cache={}
    for kind in args.kinds:
        key=mode(kind)
        if key not in data_cache:data_cache[key]=(build_phys('train',kind),build_phys('dev',kind))
        for seed in args.seeds:
            if args.resume and (WEIGHTS/f'phys_{kind}_{seed}.json').exists():continue
            fit(kind,seed,*data_cache[key],width=64,epochs=40,lr=.003,batch=256,
                wd=.01,save=True,prefix='phys_')
