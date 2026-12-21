"""Freeze all prospective adapters on the training streams before generating the confirmation test."""
from residual_net import *
from corrector_dev import split
R_SMALL=24
R_LARGE=12
REG=512.
ALPHA=.85
CAL=ROOT/'adapters'
def main_fit():
    CAL.mkdir(exist_ok=True)
    ms=scales()
    rows=[];start=time.perf_counter()
    for j in range(R_SMALL):
        n0=8192 if j<R_LARGE else 1024
        seed=35000000+j*10000
        z=dataset(n0,seed,'std','band')
        for n in (256,1024):
            d=take(z,slice(0,n))
            for alpha,name in [(0.,'plain'),(ALPHA,'paired')]:
                q=loo(d,ms,REG,alpha)
                l=q['scale']
                np.savez_compressed(CAL/f'{n}_{name}_{j}.npz',w=q['w'],scale=l)
                rows.append(dict(n=n,rep=j,method=name,lam=l,seed=seed))
            w=fit(d,ms,.02,direct=True)
            np.savez_compressed(CAL/f'{n}_direct_{j}.npz',w=w,scale=1.)
            rows.append(dict(n=n,rep=j,method='direct',lam=1.,seed=seed))
        if j<R_LARGE:
            a,b=split(z,n0)
            for alpha,name in [(0.,'plain'),(ALPHA,'paired')]:
                w=train_net(a,ms,36000000+100*j,192,alpha=alpha)
                fn=lambda x:out(ann.norm(x,ms),w)
                l=calibrate(b,fn,alpha)
                np.savez_compressed(CAL/f'{n0}_{name}_{j}.npz',*w,scale=l)
                rows.append(dict(n=n0,rep=j,method=name,lam=l,seed=seed))
            _,w=ann.train(z['x'],z['y'],480,36000000+100*j,ms=ms)
            np.savez_compressed(CAL/f'{n0}_direct_{j}.npz',*w,scale=1.)
            rows.append(dict(n=n0,rep=j,method='direct',lam=1.,seed=seed))
        save('adapt_index',rows)
        print('adapters',j,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':main_fit()
