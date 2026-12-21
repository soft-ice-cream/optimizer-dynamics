"""Diagnose all low-resolution integrators on exactly the active long-horizon shifts."""
from cost_reliability import *
from audit_control.deterministic import trajectory
import warnings
def check():
    rows=[]
    with np.load(WORK/'hidden_train.npz') as f:
        sl=slice(OFFSET,OFFSET+N)
        states={k:f[k][sl] for k in f.files if k!='clean'}
        states['start']=f['clean'][sl,H-1].astype(complex)
    grid=np.array([5,10,20,40])
    for j in range(N//BLOCK):
        batch={k:v[j*BLOCK:j*BLOCK+BLOCK] for k,v in states.items()}
        p={k:np.repeat(v,REPS,axis=0) for k,v in batch.items()}
        z=p.pop('start').astype(complex)
        p.update(q=np.sqrt(2.)*z.real,p=-np.sqrt(2.)*z.imag)
        seed=686100+10*j
        rng=np.random.default_rng(seed+1)
        shape=(len(z),len(grid),2)
        noise=p['sigma'][:,None]*(rng.normal(size=shape)+1j*rng.normal(size=shape))
        for s in (3,4,8):
            count=0
            first=np.zeros(len(z),int)
            first_large=np.zeros(len(z),int)
            def callback(par,start,eps):
                nonlocal count
                count+=1
                r=trajectory(par,start,steps=s,eps=eps,grid=(1,))[:,0]
                bad=~np.isfinite(r).all(1)
                huge=np.square(abs(r)).sum(1)>200.
                first[(first==0)&bad]=count
                first_large[(first_large==0)&huge]=count
                return r
            fail=False
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('once')
                try:
                    q=shift(p,z,np.random.default_rng(seed),noise,eps=EPS,grid=grid,stepfn=callback)
                    fail=not np.isfinite(q).all()
                except AssertionError:
                    fail=True
            idx=np.flatnonzero((first>0)|(first_large>0))
            records=[]
            for ii in idx:
                records.append(dict(start=int(OFFSET+BLOCK*j+ii//REPS),copy=int(ii%REPS),
                    shared=bool(p['shared'][ii]),nonlinear=bool(p['nonlinear'][ii]),
                    nonfinite=int(first[ii]),energy_over_200=int(first_large[ii])))
            rows.append(dict(block=j,steps=s,seed=seed,failed=fail,events=records,
                           warnings=list(set(str(a.message) for a in w))))
            print(j,s,fail,len(records),int((first>0).sum()),flush=True)
    (HERE/'cost_stability.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):check()
