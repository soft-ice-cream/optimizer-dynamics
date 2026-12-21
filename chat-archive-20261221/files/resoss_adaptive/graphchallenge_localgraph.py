"""External check of the 2-node local risk prediction on independent multi-node graphs.
A graph and its opposite-strength partner share all physical noise for cancellation
of the O(h) sampling fluctuation. Only evaluation sees these paired simulations.
"""
from graphchallenge_localrisk import *
from scipy.stats import t as student
H=.03
def runone(i):
    parent=1 if i==4 else i
    K,stress=CONF[parent]
    seed=1889200000+100000*i
    n=10 if i==4 else 5
    B=2048 if i==4 else 8192
    cal=calibration(sample(1024,5,K,bg.trial_seed(parent),stress,True))
    train=load(path(parent))
    ids=[MODES.index(k)for k in ('baseline','post','bridge')]
    W=train['weights'][ids]
    assert np.max(abs(W[:,:,0]-W[:,:,1]))<1.e-11
    blocks=[]
    for j in range(B//128):
        common=seed+10*j
        loss=[]
        for h in (H,-H):
            d=replay.simulate(128,n,K,common,strength=h,stress=stress,paired=False)
            t=d['A'][:,*np.triu_indices(n,1)]
            if h>0.:target=t
            else:assert np.array_equal(target,t)
            F=factors(d['real'],cal)
            x=np.stack([fastbp(beta*evaluate(F,h*a),n)for a,beta in W[:,:,0]],axis=2)
            r=np.logaddexp(0.,x*(1.-2.*t[...,None])).mean(1)
            loss.append((r[:,:1]-r)/H**2)
        blocks.append(.5*(loss[0]+loss[1]))
    block=np.concatenate(blocks)
    np.savez(ROOT/f'graphchallenge_localgraph_{i}.npz',seed=seed,n=n,h=H,delta=block,weights=W)
    rows=[]
    for k in (1,2):
        # Independent 2-node coefficient and the multi-node measurement.
        x=train['coeff'][:,1,ids[k]]
        y=block[:,k]
        u=x.var(ddof=1)/len(x);v=y.var(ddof=1)/len(y)
        df=(u+v)**2/(u*u/(len(x)-1)+v*v/(len(y)-1))
        rel=y.mean()-x.mean()
        radius=student.ppf(.975,df)*np.sqrt(u+v)
        m,l,h=ci(y)
        rows.append(dict(i=i,n=n,mode=MODES[ids[k]],graphs=len(y),h=H,coefficient=x.mean(),
                         measured=m,lo=l,hi=h,diff=rel,diff_lo=rel-radius,diff_hi=rel+radius))
    return rows
def main():
    rows=[]
    for i in (3,1,0,2,4):
        t=time.perf_counter()
        rows.extend(runone(i))
        save('graphchallenge_localgraph',rows)
        print(i,round(time.perf_counter()-t,2),[(x['mode'],round(float(x['measured']),6),
             round(float(x['diff_lo']),6),round(float(x['diff_hi']),6))for x in rows[-2:]],flush=True)
if __name__=='__main__':main()
