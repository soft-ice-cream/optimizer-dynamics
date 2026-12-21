"""Independent deployment checks for exported students; no PyTorch required."""
from common import np,ROOT,save
from period_core import draws
from ends_layer import extract
from ends_geo_pf_neural import DESIGN,transport,deploy
from posterior_gate import AMP

def independent(y,m,tau,file):
    # Re-express the neural gating using direct matrix products.
    with np.load(file,allow_pickle=False)as model:
        x=extract(y,m,tau)
        a=(x['odd']/model['width']).clip(-8.,8.)
        h=((x['even']-model['mean'])/model['sd']).clip(-5.,5.)
        for k in ('i','h'):
            p=h@model['w'+k]+model['b'+k]
            h=p/(1.+np.exp(-p))
        delta=((h@model['wo']+model['bo'])*a).sum(1)
        return AMP*np.sqrt(y.shape[1])*tau*(x['mixed']+float(model['scale'])*delta)

def check():
    rows=[]
    for i,(m,K,c)in enumerate(DESIGN):
        n=95;tau=c/K
        seed=3009100000+100*i
        d=draws(n,K,m,seed)
        rng=np.random.default_rng(seed+1)
        y,M,_,_=transport.anchor(d,m,tau,rng,'prior')
        file=ROOT/f'ends_geo_pf_student_{i}.npz'
        f=deploy(y,file)
        q=rng.permutation(n)
        r=deploy(y[q]*np.array([1.,-1.]),file)
        z=np.concatenate([deploy(y[:13],file),deploy(y[13:87],file),deploy(y[87:],file)])
        e=independent(y,m,tau,file)
        repack=np.max(abs(f-z))
        anti=np.max(abs(f[q]+r))
        dense=np.max(abs(f-e))
        assert max(repack,anti,dense)<1.e-7
        rows.append(dict(i=i,m=m,K=K,c=c,n=n,seed=seed,repack=repack,
                          antisymmetry=anti,dense=dense,bytes=file.stat().st_size))
    save('ends_geo_pf_student_check',rows)
    print({k:max(q[k]for q in rows)for k in ('repack','antisymmetry','dense','bytes')})

if __name__=='__main__':check()
