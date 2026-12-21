"""Use separate runtime environments for physical simulation and model training."""
from common import *
def dump(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    def items():
        for k,v in data.items():
            if isinstance(v,dict):
                for a,b in v.items():yield k+'__'+a,b
            else:yield k,v
    f=path.with_suffix('.tmp.npz')
    np.savez(f,**dict(items()))
    f.replace(path)
def load(path):
    values={}
    with np.load(path,allow_pickle=False)as z:
        for k,b in z.items():
            if '__' in k:
                a,c=k.split('__')
                values.setdefault(a,{})[c]=b
            else:values[k]=b
    return values
def devfile(m,u):return ROOT/'period_dev_cache'/f'{m}_{u}.npz'
def dev():
    import period_dev as pd
    for m in (3,2,1):
        s=1421000000+m*100000
        if not devfile(m,'test').exists():dump(devfile(m,'test'),pd.newdata(8192,12,m,s+20000,labels=False))
        for u in range(3):
            if not devfile(m,u).exists():dump(devfile(m,u),pd.newdata(2048,12,m,s+1000*u,global_fit=True))
        print(m,'ready',flush=True)
if __name__=='__main__':dev()
