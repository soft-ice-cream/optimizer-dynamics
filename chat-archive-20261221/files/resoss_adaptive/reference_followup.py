"""Independent post-primary check of the n=16 nominal arm. See reference_protocol.md."""
from common import np,time,ROOT,HERE,os,save,record
from reference_score import BANK,PYTHON,fill,load,spec
from reference_eval import RATIOS,DRAWS,LIMIT
from calibrated_test import wilson,difference
from paired_stats import adjust
import reference_test as rt
from scipy.stats import beta,binomtest
from threadpoolctl import threadpool_limits
import numba
import subprocess
import math

def generate():
    BANK.mkdir(exist_ok=True)
    p=subprocess.Popen([str(PYTHON),'-X','utf8','-B','-u',str(HERE/'reference_draw.py')],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=HERE,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    try:
        for j in range(3):fill(p,3,j)
    finally:
        p.stdin.close()
        p.stdout.close()
        if p.wait():raise RuntimeError('Physical generator failed')

def run():
    start=time.perf_counter()
    generate()
    z=[load(3,j) for j in range(3)]
    seeds=np.concatenate([spec(3,j)[-1] for j in range(3)])
    assert len(seeds)==384 and min(np.diff(seeds))>=1000 and seeds.max()<1128000000
    err=[]
    for j in range(3):
        with np.load(spec(3,j)[0],allow_pickle=False) as bank:err.append(float(bank['err']))
    ready=time.perf_counter()
    rows=[];diff=[];archive={};flags=[]
    n=16
    for h,r in enumerate(RATIOS):
        m=int(n*r);ref=z[2][:,:m]
        for sig in (0,1):
            t=z[sig]
            seed=1128000000+1000*h+100*sig
            nums,den,_=rt._panel(t[:,:,0],ref[:,:,0],DRAWS,LIMIT,seed,t[:,:,1],ref[:,:,1])
            assert nums.shape==(16384,4)
            exact=math.comb(n+m,n)<=LIMIT
            if n==m:assert (nums[:,0]==nums[:,2]).all()
            dec=20*nums<=den
            for k,method in enumerate(rt._METHODS):
                v=dec[:,k]
                uid=f'audit_{len(rows)}'
                archive[uid]=nums[:,k].astype(np.uint16)
                main=not sig and method=='mean'
                if main:flags.append(v)
                count=int(v.sum())
                rate,lo,hi=wilson(v)
                p=binomtest(count,len(v),.05,alternative='greater').pvalue if main else ''
                upper=beta.ppf(1-.05/3,count+1,len(v)-count) if main else ''
                rows.append(dict(uid=uid,case='full',n=n,m=m,r=r,measure='power' if sig else 'fpr',
                    method=method,groups=len(v),k=count,rate=rate,low=lo,high=hi,upper_joint=upper,
                    mode='exact' if exact else 'mc',seed='' if exact else seed,denominator=den,
                    p=p,primary=int(main),holm=''))
                api=rt.score_test(t[0,:,int(k==3)],ref[0,:,int(k==3)],
                    statistic='mean' if k==3 else method,seed=seed,draws=DRAWS,exact_limit=LIMIT)
                assert den==api['denominator'] and nums[0,k]==api['numerator']
            if sig:
                for j in (3,1):
                    diff.append(dict(case='full',n=n,m=m,r=r,method='mean',reference=rt._METHODS[j],
                        **difference(dec[:,0],dec[:,j]),primary=1,holm=''))
        print('Follow-up ratio',r,'seconds',round(time.perf_counter()-ready,2),flush=True)
    assert adjust(rows)==3 and adjust(diff)==6
    save('reference_followup',rows)
    save('reference_followup_effects',diff)
    np.savez_compressed(ROOT/'reference_followup_outcomes.npz',**archive)
    for v in rows:
        scores=archive[v['uid']].astype(np.int64)
        assert len(scores)==v['groups'] and int((scores*20<=v['denominator']).sum())==v['k']
    record('reference_followup',dict(records=384*4096,groups=16384,min_seed=seeds.min(),
        max_seed=seeds.max(),max_error=max(err),setup_wall=ready-start,
        eval_wall=time.perf_counter()-ready,first_group_replays=len(rows),
        overlap_r1_r4=int((flags[1]&flags[2]).sum())))

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):run()
