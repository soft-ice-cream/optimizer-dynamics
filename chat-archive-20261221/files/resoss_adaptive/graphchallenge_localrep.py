"""Post-hoc extra Monte Carlo check for the independent pair coefficient.
No estimator parameters changed after the first paired study.
"""
from graphchallenge_localrisk import *
from scipy.stats import ttest_ind
from paired_stats import adjust
def fname(i):return ROOT/f'graphchallenge_localrep_{i}.npz'
def run(i):
    k,stress=CONF[i]
    seed=1887000000+40000*i
    cal=calibration(sample(1024,5,k,bg.trial_seed(i),stress,True))
    z=load(path(i));W=z['weights'];w=W[:,0]*W[:,1]
    coeff=[]
    h=.03
    tic=time.perf_counter()
    for l in range(128):
        s=seed+10*l
        d=replay.simulate(256,2,k,s,strength=h,stress=stress,paired=True,prob=1.)
        ym=replay.simulate(256,2,k,s,strength=-h,stress=stress,paired=False,prob=1.)['real']
        obs=summaries(d['free'],cal)[0]
        c=(summaries(d['real'],cal)[0]-summaries(ym,cal)[0])/(2.*h)
        values=((obs@w.T)**2-2.*c@w.T)/8.
        coeff.append((values[:,:1]-values).mean(0))
    np.savez(fname(i),coeff=coeff)
    print(i,round(time.perf_counter()-tic,2),flush=True)
def report():
    records=[]
    for i in range(5):
        p=1 if i==4 else i
        z=load(ROOT/f'graphchallenge_localgraph_{i}.npz')['delta']
        for j,kind in enumerate(('post','bridge'),1):
            a=load(path(p))['coeff'][:,1,MODES.index(kind)]
            b=load(fname(p))['coeff'][:,MODES.index(kind)]
            y=z[:,j]
            for trial,x in [('initial',a),('fresh',b)]:
                v=ttest_ind(y,x,equal_var=False)
                m,l,u=ci(x)
                records.append(dict(i=i,mode=kind,trial=trial,n=len(x)*256,prediction=m,lo=l,hi=u,
                                  observed=y.mean(),diff=y.mean()-m,p=v.pvalue,primary=1,holm=''))
    assert adjust(records)==20
    save('graphchallenge_localrep',records)
    print('Minimum adjusted p',min(r['holm']for r in records))
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='report':report()
    else:
        seq=list(map(int,sys.argv[1:]))or [3,1,0,2]
        for i in seq:run(i)
