"""Independent small enumerations, calibration simulation, raw replay and result audit."""
from common import np,ROOT,table,record,save,os,HERE,json
import subprocess
import math
import itertools
from scipy.stats import binomtest,rankdata,binom,beta
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import numba
import reference_test as rt
from reference_score import load,CASES,SIZE,PYTHON
from reference_eval import DRAWS,LIMIT

SEED=1126000000

def brute(z,n,ids):
    z=np.asarray(z)
    mask=np.zeros(len(z),bool);mask[list(ids)]=True
    a=z[mask];b=z[~mask]
    val=a.mean()-b.mean()
    rank=rankdata(z)[mask].sum()
    if min(n,len(b))<2:return val,rank
    v=a.var(ddof=1)/n+b.var(ddof=1)/len(b)
    stat=val/np.sqrt(v) if v else (np.sign(val)*np.inf if val else 0.)
    return val,rank,stat

def tiny():
    # Exhaustive direct Welch, Mann-Whitney and two-sample mean calculations.
    tested=0
    for n in range(1,6):
        for m in range(1,6):
            N=n+m
            for z in (np.ones(N),np.arange(N),np.array([1,1,0,2,2,1,3,1,2,0])[:N],
                      np.array([0.,5.,5.,5.,5.,5.,5.,5.,5.,5.])[:N]):
                stats=np.array([brute(z,n,c) for c in itertools.combinations(range(N),n)])
                for j,method in enumerate(rt._METHODS[:stats.shape[1]]):
                    v=rt.score_test(z[:n],z[n:],statistic=method,seed=SEED)
                    expected=int((stats[:,j]>=stats[0,j]-1.e-11).sum())
                    assert v['mode']=='exact' and v['denominator']==len(stats)
                    assert v['numerator']==expected,(n,m,z,method,v,expected)
                    tested+=1
    for n,m in ((4,1),(4,4),(16,4)):
        d=rt.score_test(np.ones(n),np.zeros(m),seed=SEED)
        assert d['numerator']==1 and d['denominator']==math.comb(n+m,n)
        assert d['reject']==(m>1)
    for name in ('mean','rank','student'):
        d=rt.score_test(np.ones(64),np.ones(32),seed=SEED,statistic=name)
        assert d['pvalue']==1. and d['mode']=='monte_carlo'
    # One known stratum per arm, with no overlap.
    q=rt.score_test([1,2],[3,4],strata=(['a','a'],['b','b']),seed=SEED)
    assert q['pvalue']==1. and q['matched_strata']==0 and q['unmatched_strata']==2
    # Mixed matched strata and two unmatched strata. Seven observations can
    # exchange labels. The two unmatched records never contribute.
    x=[6,2,1,100];y=[1,2,2,3,-100]
    a=[0,0,1,2];b=[0,1,1,1,3]
    q=rt.score_test(x,y,strata=(a,b),seed=SEED)
    counts=[sum(i)+v for i in itertools.combinations([6,2,1],2) for v in [1,2,2,3]]
    k=sum(v>=9 for v in counts)
    assert q['numerator']==k and q['denominator']==12 and q['matched_strata']==2
    assert q['unmatched_strata']==2
    for wrong in (
        lambda:rt.score_test([], [1]),
        lambda:rt.score_test([np.nan], [1]),
        lambda:rt.score_test([1], [2],statistic='student'),
        lambda:rt.score_test([1], [2],seed=2**32),
        lambda:rt.score_test([1], [2],strata=([0,1],[0])),
        lambda:rt.score_test([1], [2],strata=([0],[np.nan])),
        lambda:rt.score_test([1], [2],strata=([0],['0'])),
        lambda:rt.score_test([1], [2],alpha=0),
        lambda:rt.frozen_decision([1,1],rt.calibrate_reusable(np.ones((4,2)))),
        lambda:rt.frozen_decision([1,1],rt.calibrate_reusable(np.ones((59,1)))),
        lambda:rt.waveform_test([1], [2],.06,1.)):
        try:wrong()
        except ValueError:continue
        raise AssertionError('Invalid input accepted')
    return dict(exact_bruteforce=tested,invalid_input=11,boundary=3,tie_mc=3,
                stratified_enumeration=q,no_overlap=True)

def tolerance():
    rows=[]
    for M in (1,4,58,59,100,2048):
        z=np.arange(2*M).reshape(M,2)
        c=rt.calibrate_reusable(z)
        k=c['rank']
        assert c['min_groups']==59 and c['available']==(M>=59)
        assert binom.cdf(k-1,M,.05)<=.05<binom.cdf(k,M,.05)
        if k:
            assert c['upper_fpr']<=.05 and c['threshold']==float(z[-k].mean())
            assert not rt.frozen_decision(z[-k],c)['reject']
            assert rt.frozen_decision(z[-k]+1,c)['reject']
        rows.append(c)
    return rows

def randomization():
    # Uniform labeling of a fixed pool with distinct subset sums, independent
    # of the permutation stream. No Gaussian approximation in the null test.
    g=np.random.default_rng(SEED+1)
    M=16384;N=30;n=9
    vals=np.exp2(np.arange(N))
    z=vals[g.random((M,N)).argsort(1)]
    nums,den,_=rt._panel(z[:,:n],z[:,n:],199,0,SEED+2)
    d={}
    for k in (1,5,10,20,100):
        obs=int((nums[:,0]<=k).sum())
        bt=binomtest(obs,M,k/den).pvalue
        # MC ranks are conservative in the presence of duplicate allocations.
        # Here the chance of any duplicate of the observed allocation is < 2e-5.
        assert bt>1.e-6,(obs,k,bt)
        d[k]=dict(alpha=k/den,k=obs,empirical=obs/M,binomial_check=bt)
    exact=vals[:8][g.random((M,8)).argsort(1)]
    nums,den,_=rt._panel(exact[:,:3],exact[:,3:],199,LIMIT,SEED+3)
    assert den==56
    k=int((nums[:,0]<=2).sum())
    assert binomtest(k,M,2/56).pvalue>1.e-6
    # Mean-only stratified implementation must agree with ordinary permutation.
    for n in (6,15,24):
        nums,den,_=rt._panel(z[:40,:n],z[:40,n:],999,0,SEED+4)
        q,den2,_=rt._layer_panel(z[:40],[(n,N-n)],999,0,SEED+4)
        assert den==den2 and np.array_equal(q,nums[:,0])
    return dict(groups=M,mc=d,exact=dict(alpha=2/56,k=k,rate=k/M),one_layer=True)

def raw_replay():
    p=subprocess.Popen([str(PYTHON),'-X','utf8','-B','-u',str(HERE/'reference_draw.py')],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=HERE,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    payload=(json.dumps([SIZE,1100000000,.06,.5,False,False])+'\n').encode('ascii')
    data,_=p.communicate(payload)
    assert p.returncode==0 and len(data)==SIZE*192*8
    y=np.frombuffer(data,dtype='<f8').reshape(SIZE,12,16).copy()
    x=load(0,0).reshape(-1,2)[:,0]
    v=rt.waveform_test(y[:32],y[32:96].reshape(-1,192),.06,.5,seed=SEED+5)
    u=rt.score_test(x[:32],x[32:96],seed=SEED+5)
    assert u['pvalue']==v['pvalue'] and abs(u['observed']-v['observed'])<1.e-12
    return v

def adjusted(ps):
    inds=np.argsort(ps)
    out=np.zeros(len(ps))
    out[inds]=np.minimum(1.,np.maximum.accumulate(np.asarray(ps)[inds]*np.arange(len(ps),0,-1)))
    return out

def audit_followup():
    rows=table('reference_followup')
    diffs=table('reference_followup_effects')
    assert len(rows)==24 and len(diffs)==6
    index={};fpr=[];ps=[];paired=[]
    with np.load(ROOT/'reference_followup_outcomes.npz',allow_pickle=False) as db:
        assert len(db.files)==len(rows)
        for row in rows:
            nums=db[row['uid']].astype(int)
            den=int(row['denominator'])
            assert nums.min()>=1 and nums.max()<=den and len(nums)==16384
            v=nums*20<=den
            n=int(v.sum())
            assert n==int(row['k']) and abs(v.mean()-float(row['rate']))<1.e-13
            if row['measure']=='power':
                index[row['r'],row['method']]=v
            elif row['method']=='mean':
                p=binom.sf(n-1,len(v),.05)
                assert abs(p-float(row['p']))<1.e-12
                assert abs(binom.cdf(n,len(v),float(row['upper_joint']))-.05/3)<1.e-10
                ps.append(p);fpr.append(float(row['holm']))
    assert np.allclose(adjusted(ps),fpr)
    for row in diffs:
        a=index[row['r'],'mean'];b=index[row['r'],row['reference']]
        n=int((a&~b).sum());m=int((b&~a).sum())
        assert n==int(row['n10']) and m==int(row['n01'])
        assert abs(a.mean()-b.mean()-float(row['delta']))<1.e-13
        paired.append(2.*binom.cdf(min(n,m),n+m,.5))
    assert np.allclose(adjusted(paired),[float(row['holm']) for row in diffs],rtol=1.e-7,atol=1.e-322)
    return dict(rows=len(rows),effects=len(diffs),fpr=len(fpr))

def tail_logs(mismatch):
    # Some stress mismatches have p < 1e-324. Check both the raw tails and
    # Holm ordering without first converting the probabilities to float64.
    tails=[]
    for row in mismatch:
        n=int(row['groups']);k=int(row['k'])
        v=binom.logpmf(np.arange(k,n+1),n,.05)
        tails.append(min(0.,float(logsumexp(v))))
    ids=np.argsort(tails);N=len(tails)
    adjusted=np.empty(N)
    adjusted[ids]=np.minimum(0.,np.maximum.accumulate(np.asarray(tails)[ids]+np.log(np.arange(N,0,-1))))
    out=[]
    for row,p,u in zip(mismatch,tails,adjusted):
        assert abs(np.exp(p)-float(row['p']))<1.e-10
        assert abs(np.exp(u)-float(row['holm']))<1.e-10
        out.append(dict(uid=row['uid'],case=row['case'],env=row['env'],r=row['r'],
                        method=row['method'],log10_p=p/np.log(10.),log10_holm=u/np.log(10.)))
    save('reference_logtails',out)
    return float(adjusted.min()/np.log(10.))

def audit():
    main=table('reference_results')
    paired=table('reference_effects');mismatch=table('reference_mismatch')
    reuse=table('reference_reuse')
    db=np.load(ROOT/'reference_outcomes.npz',allow_pickle=False)
    assert len(db.files)==len(main)+len(reuse)
    index={}
    for r in main+reuse:
        z=db[r['uid']]
        assert len(z)==int(r['groups']) and z.min()>=1 and z.max()<=int(r['denominator'])
        k=int((z.astype(np.int64)*20<=int(r['denominator'])).sum())
        assert k==int(r['k']) and abs(k/len(z)-float(r['rate']))<1.e-13
        if 'lower_joint' in r:
            v=beta.ppf(.05/192,k,len(z)-k+1) if k else 0.
            assert abs(v-float(r['lower_joint']))<1.e-13
        elif r['env']=='nom' and r['measure']=='power':
            index[r['case'],r['n'],r['method'],r['r']]=z.astype(int)*20<=int(r['denominator'])
    for rows in (paired,mismatch):
        ps=[]
        for r in rows:
            if rows is paired:
                u=index[r['case'],r['n'],r['method'],r['r']]
                v=index[r['case'],r['n'],r['reference'],r['r_reference']]
                a=int((u&~v).sum());b=int((v&~u).sum())
                assert a==int(r['n10']) and b==int(r['n01'])
                assert abs(u.mean()-v.mean()-float(r['delta']))<1.e-13
                p=binomtest(a,a+b).pvalue if a+b else 1.
            else:p=binomtest(int(r['k']),int(r['groups']),.05,alternative='greater').pvalue
            ps.append(p)
            assert abs(p-float(r['p']))<1.e-13
        assert np.allclose(adjusted(ps),[float(r['holm']) for r in rows],atol=1.e-13,rtol=1.e-12)
    # Recompute first groups through the public API, including strata, short records
    # and complementary assignments. Retain only one case's arrays at any time.
    replayed=0
    for i,(case,eps,lam,n0) in enumerate(CASES):
        data=[load(i,j)[0].copy() for j in range(7)]
        for r in main:
            if r['case']!=case or r['env']=='large':continue
            env=r['env'];n=int(r['n']);m=int(r['m']);signal=int(r['measure']=='power')
            name=r['method'];c=int(name=='old');s=int(r['seed'] or SEED+6)
            t=data[signal][:n,c];u=data[2][:m,c]
            strata=None
            if env in ('stress','stress_nom'):t=data[signal+4][:n,c]
            if env in ('stress','nom_stress'):u=data[6][:m,c]
            if env=='var4':
                a=(1.+np.sqrt(7.))/2.
                t=a*t+(1.-a)*data[3][:n,c]
            if env in ('mix','strat'):
                a=n//4;b=n-a
                t=np.r_[data[signal+4][:b,c],data[signal][:a,c]]
                u=np.r_[data[6][:a,c],data[2][:b,c]]
                if env=='strat':strata=(np.arange(n)>=b,np.arange(n)>=a)
            name='mean' if name=='old' else name
            d=rt.score_test(t,u,statistic=name,seed=s,strata=strata,draws=DRAWS,exact_limit=LIMIT)
            assert d['denominator']==int(r['denominator'])
            assert d['numerator']==db[r['uid']][0],(r,d,db[r['uid']][0])
            replayed+=1
    r1=index['full','16','mean','1.0']
    assert len(r1)==2048
    flags=[]
    for ratio in ('1.0','4.0'):
        row=next(r for r in main if r['env']=='nom' and r['case']=='full' and r['n']=='16'
                 and r['r']==ratio and r['method']=='mean' and r['measure']=='fpr')
        flags.append(db[row['uid']].astype(int)*20<=int(row['denominator']))
    db.close()
    return dict(rows=len(main),panels=len(reuse),effects=len(paired),mismatch=len(mismatch),
                first_group_replays=replayed,min_log10_holm=tail_logs(mismatch),
                primary_overlap_r1_r4=int((flags[0]&flags[1]).sum()))

def main():
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        out=dict(tiny=tiny(),tolerance=tolerance(),randomization=randomization(),raw_replay=raw_replay())
        if (ROOT/'reference_results.csv').is_file():out['audit']=audit()
        if (ROOT/'reference_followup.csv').is_file():out['audit_followup']=audit_followup()
        print(out)
        record('reference_checks',out)

if __name__=='__main__':main()
