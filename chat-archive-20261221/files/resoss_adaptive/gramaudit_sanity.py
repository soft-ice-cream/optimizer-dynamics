"""Independent consistency checks on the locked split-pool comparison.

The analytic work-model predictor is an exploratory comparator. Its p-values
use a separate family and do not replace the pre-specified primary tests.
"""
from common import np, save, table
from scipy.stats import ttest_1samp, binomtest
from gram_sensor import law
from gramaudit_validation import BASE, PRIMARY, METHODS, RUNS, DESIGN, N, SIZES, seed


def holm(raw):
    # Re-implement with a scalar recursion to check the vectorized primary.
    p=[None]*len(raw)
    v=0.
    for i,j in enumerate(sorted(range(len(raw)),key=raw.__getitem__)):
        v=max(v,min(1.,(len(raw)-i)*raw[j]))
        p[j]=v
    return p


def sanity():
    raw=table('gramaudit_trial_2_0')+table('gramaudit_trial_2_1')
    src=table('gramaudit_trial_primary')
    assert len(src)==48 and len(raw)==len(DESIGN)*len(SIZES)*len(METHODS)*RUNS
    d={}
    seen=set()
    for r in raw:
        i=int(r['i'])
        u=int(r['u'])
        n=int(r['n'])
        m,K,la=DESIGN[i]
        assert m==int(r['m']) and K==int(r['K']) and la==float(r['la'])
        assert n in SIZES and 0<=u<RUNS and r['method'] in METHODS
        assert float(r['variance'])>=0.
        assert abs(float(r['primary'])*la**2/K-float(r['absolute']))<1.e-13
        assert int(r['seed_left'])==seed(i,u,0) and int(r['seed_right'])==seed(i,u,1)
        key=i,u,n,r['method']
        assert key not in d
        d[key]=r
        if n==N and r['method']==BASE:
            assert float(r['primary'])==0. and float(r['raw'])==0.
            count=min(128,max(1,8192//K))
            for j in (0,1):
                for k in range((N+count-1)//count):
                    z=seed(i,u,j)+3*k
                    assert z not in seen and z+1 not in seen
                    seen.add(z)
                    seen.add(z+1)
    print('rows',len(d),'seeds',len(seen),flush=True)
    rows=[]
    for r in src:
        i=int(r['i'])
        m,K,la=DESIGN[i]
        name=r['method']
        assert name in PRIMARY
        def get(column,name=name):
            return np.asarray([float(d[i,u,N,name][column]) for u in range(RUNS)])
        x=get('primary')
        alt=x-get('primary','analytic')
        score=float(ttest_1samp(x,0.).pvalue)
        score2=float(ttest_1samp(alt,0.).pvalue)
        assert not np.any(x==0.)
        pos=np.count_nonzero(x>0.)
        assert pos==int(r['positive'])
        signs=float(binomtest(pos,RUNS).pvalue)
        assert abs(score-float(r['p']))<1.e-11 and abs(signs-float(r['p_sign']))<1.e-11
        assert abs(x.mean()-float(r['mean']))<1.e-11
        assert np.allclose(x*la**2/K,get('absolute'))
        v=get('variance')
        b=get('variance',BASE)
        ratio=v.sum()/b.sum()
        assert abs(ratio-float(r['variance_ratio']))<1.e-12
        lo=(x.sum()-x.max())/(RUNS-1)
        hi=(x.sum()-x.min())/(RUNS-1)
        e=get('hit')
        M,B=law(K,m,la)
        work=B@np.linalg.solve(M,B)
        def se(v):
            return v.std(ddof=1)/np.sqrt(len(v))
        result=dict(i=i,m=m,K=K,la=la,method=name,p=score,p_sign=signs,mean=x.mean(),
                    se=se(x),lo=lo,hi=hi,max_fraction=abs(x).max()/abs(x).sum(),
                    hits=int(e.sum()),ratio=ratio,analytic=alt.mean(),analytic_se=se(alt),
                    analytic_wins=int(np.sum(alt>0.)),analytic_p=score2,
                    absolute=x.mean()*la**2/K,vs_null_pct=300.*x.mean()*la**2/K,
                    vs_work_pct=100.*x.mean()/work,base_var=b.mean(),new_var=v.mean())
        for mark in ('sensor','path','raw'):
            diff=get(mark)-x
            result[mark+'_delta']=diff.mean()
            result[mark+'_se']=se(diff)
            result[mark+'_z']=diff.mean()/se(diff)
        rows.append(result)
    for a,b in (('p','holm'),('p_sign','holm_sign'),('analytic_p','analytic_holm')):
        values=holm([x[a]for x in rows])
        for x,r,p in zip(rows,src,values):
            if b!='analytic_holm':
                assert abs(float(r[b])-p)<1.e-11
            x[b]=p
    save('gramaudit_trial_sanity',rows)
    for method in PRIMARY:
        g=[r for r in rows if r['method']==method]
        wins=lambda k='mean':(sum(q[k]>0. for q in g),sum(q[k]<0. for q in g))
        print(method,'wins/base',wins(),'wins/analytic',wins('analytic'),
              'loo_stable',sum(q['lo']*q['hi']>0 for q in g),'hits',sum(q['hits']for q in g),flush=True)
        for f in ('holm','holm_sign','analytic_holm'):
            key='analytic' if f=='analytic_holm'else 'mean'
            print(f,[(q['i'],int(np.sign(q[key]))) for q in g if q[f]<.05],flush=True)
        print('ratio',np.median([q['ratio']for q in g]),
              'work %',np.median([q['vs_work_pct']for q in g]),
              'max abs z',*[max(abs(q[k+'_z'])for q in g)for k in ('sensor','path','raw')],flush=True)


if __name__=='__main__':sanity()
