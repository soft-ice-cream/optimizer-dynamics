"""Unadjusted paired intervals, familywise tests and rollout noise accounting."""
from orconfirm_score import *
from common import save
from scipy.stats import t as student,binomtest
from itertools import combinations
def interval(v):
    v=np.atleast_1d(v)
    se=v.std(ddof=1)/np.sqrt(len(v))
    mid=v.mean()
    h=student.ppf(.975,len(v)-1)*se
    return mid,mid-h,mid+h
def exact_flip(v):
    # Two-sided statistic |sum(v)|. Conditional validity requires the null
    # sign-symmetry assumption. Split the 24 coordinates for exact counting.
    def sums(x):
        a=np.zeros(1)
        for q in x:a=np.r_[a+q,a-q]
        return a
    l=sums(v[:len(v)//2])
    r=np.sort(sums(v[len(v)//2:]))
    d=max(0.,abs(v.sum())-64*np.finfo(float).eps*abs(v).sum())
    if d==0:return 1.
    pos=len(r)-np.searchsorted(r,d-l,'left')
    neg=np.searchsorted(r,-d-l,'right')
    return float((pos+neg).sum()/(len(l)*len(r)))
def tests(v):
    avg,lo,hi=interval(v)
    se=v.std(ddof=1)/np.sqrt(len(v))
    pos=int((v>0.).sum())
    nz=int((v!=0.).sum())
    p=2*student.sf(abs(avg/se),len(v)-1)if se>0. else float(avg==0.)
    return dict(delta=avg,lo=lo,hi=hi,plus=pos,nz=nz,p=p,sign=binomtest(pos,nz).pvalue if nz else 1.,
                flip=exact_flip(v),se=se)
def holm(rows,field='p',target='holm'):
    vals=np.array([r[field]for r in rows])
    ix=np.argsort(vals,kind='stable')
    base=np.minimum(1.,np.maximum.accumulate(vals[ix]*np.arange(len(ix),0,-1)))
    assert np.isfinite(base).all()
    for i,v in zip(ix,base):rows[i][target]=v
def res(c):
    d=load(scored(c))
    assert tuple(d['keys'])==ALL and tuple(d['cols'])==COL
    assert tuple(d['case'])==c and d['seed']==base(c) and d['hash']==HASH
    assert d['n']==NTEST and d['train']==N
    assert np.isfinite(d['stat']).all()and np.isfinite(d['cov']).all()
    return d
def report():
    rows=[];numerics=[];risk=[];mom=[];main=[];extra=[];compare=[]
    assert all(scored(c).exists()for c in DESIGN)
    for i,tau in enumerate(DURATIONS):
        for m in (1,2,3):
            block=[res((m,i,u))for u in range(R)]
            info=dict(m=m,i=i,tau=tau)
            z=np.stack([d['stat']for d in block])
            v=np.stack([d['cov']for d in block])
            moments=np.stack([d['mom']for d in block])
            for u,d in enumerate(block):
                for j,name in enumerate(ALL):
                    rows.append(dict(**info,u=u,seed=base((m,i,u)),key=name,**dict(zip(COL,z[u,j]))))
                numerics.append(dict(**info,u=u,**dict(zip(['train_y','zero_shift','train_qr','test_y','test_qr',
                        'logZ','mean','null_logZ','null_mean','order','order_null','contrast'],d['check'],strict=True))))
            for j,k in enumerate(METHODS):
                for h,field in enumerate(('score_m2','gradient_m2','P1_m2','P2_m2','export')):
                    if h==0 and k=='hard':continue
                    avg,lo,hi=interval(moments[:,j,h])
                    rel=(moments[:,j,h]/np.maximum(moments[:,1,h],1.e-30)).mean()if h<4 else ''
                    mom.append(dict(**info,key=k,field=field,mean=avg,lo=lo,hi=hi,rel=rel))
            signed=z[:,0]-z[:,1]
            signed[:,3:]*=-1.
            assert signed.shape==(R,len(COL))
            for h,name in enumerate(COL):
                family='main' if h<2 else ('hard' if h==2 else 'mse')
                se=np.sqrt(v[:,h,h].mean()/NTEST)
                item=dict(**info,metric=name,family=family,trial_noise=se,hard_ratio=np.sqrt(v[:,h,h].mean()/v[:,2 if h<3 else 5,2 if h<3 else 5].mean()),
                            **tests(signed[:,h]))
                main.append(item)
                for j,k in enumerate(ALL):
                    avg,lo,hi=interval(z[:,j,h])
                    risk.append(dict(**info,key=k,metric=name,mean=avg,lo=lo,hi=hi))
                    if j>=2:
                        delta=(z[:,0,h]-z[:,j,h])*(1. if h<3 else -1.)
                        avg,lo,hi=interval(delta)
                        extra.append(dict(**info,key=k,metric=name,delta=avg,lo=lo,hi=hi,plus=int((delta>0.).sum())))
            for a in (0,3):
                for j,k in combinations(range(a,a+3),2):
                    compare.append(dict(**info,first=COL[j],second=COL[k],**tests(signed[:,j]-signed[:,k])))
    for fam,count in [('main',24),('hard',12),('mse',36)]:
        a=[r for r in main if r['family']==fam]
        assert len(a)==count
        holm(a)
        holm(a,'sign','holm_sign')
        holm(a,'flip','holm_flip')
    assert len(compare)==72
    holm(compare)
    for name,output in [('runs',rows),('numerics',numerics),('means',risk),('moments',mom),('main',main),
                 ('extra',extra),('consistency',compare)]:save('orconfirm_'+name,output)
    for target in ('holm','holm_sign','holm_flip'):
        print(target,'positive, negative')
        for name in COL:
            seq=[z for z in main if z['metric']==name and z[target]<.05]
            print(name,sum(z['delta']>0 for z in seq),sum(z['delta']<0 for z in seq))
    print('consistency rejections',sum(z['holm']<.05 for z in compare))
    print('max numeric discrepancies',{k:max(v[k]for v in numerics)for k in list(numerics[0])[4:]})
if __name__=='__main__':report()
