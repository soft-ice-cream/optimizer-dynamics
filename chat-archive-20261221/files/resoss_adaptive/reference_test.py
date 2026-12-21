"""Finite-sample, one-sided tests with an independent negative reference.

See reference_protocol.md. Scores must be fixed before labels are examined.
No training, null threshold, reference file, GPU, or PyTorch required.
"""
import itertools
import math
import operator
import numpy as np
from scipy.stats import rankdata,binom,beta
from numba import njit

_METHODS=('mean','rank','student','old')
_RND=np.finfo(np.float64).eps

def _real(x,ndim):
    x=np.asarray(x)
    if np.iscomplexobj(x) or x.ndim!=ndim or not x.size:
        raise ValueError(f'Require a nonempty {ndim}-dimensional array of real values')
    x=np.ascontiguousarray(x,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError('Non-finite score or measurement')
    return x

def _options(draws,exact_limit,seed):
    d,e=operator.index(draws),operator.index(exact_limit)
    if d<1 or e<0:raise ValueError('Require draws >= 1, exact_limit >= 0')
    s=(int(np.random.SeedSequence().generate_state(1)[0]) if seed is None
       else operator.index(seed))
    if not 0<=s<2**32:raise ValueError('Expected a uint32 seed')
    return d,e,s

def _norm(x):
    # Symmetric affine map per pooled sample. Remove any common large offset
    # before division if possible to preserve small differences.
    mn=x.min(axis=1,keepdims=True);mx=x.max(axis=1,keepdims=True)
    mid=.5*mn+.5*mx
    z=x-mid
    scale=np.abs(z).max(axis=1,keepdims=True)
    return np.ascontiguousarray(z/np.where(scale>0.,scale,1.))

@njit(inline='always')
def _welch(s,v,total,q,n,m):
    if min(n,m)<2:return 0.
    a=s/n;b=(total-s)/m
    # Pooled values live in [-1,1]. Roundoff near a point mass
    # must not turn an all-tied group into a spurious nonzero variance.
    tn=v-s*a
    tm=(q-v)-(total-s)*b
    tol=32.*_RND*(n+m)
    if tn<=tol:tn=0.
    if tm<=tol:tm=0.
    var=tn/(n*(n-1))+tm/(m*(m-1))
    if var>0.:return (a-b)/np.sqrt(var)
    return np.inf if a>b+tol else (-np.inf if b>a+tol else 0.)

@njit(inline='always')
def _ge(a,b,tol):
    if a>=b:return 1
    if np.isfinite(a) and np.isfinite(b) and b-a<=tol*max(1.,abs(b)):return 1
    return 0

@njit
def _draw_all(x,rank,old,n,draws,seed,combos):
    """Shared assignments for all four statistics. Test occupies first n."""
    np.random.seed(seed)
    M,N=x.shape
    m=N-n
    k=min(n,m)
    exact=len(combos)>0
    B=len(combos) if exact else draws
    plus=0 if exact else 1
    out=np.full((M,4),plus,np.int64)
    obs=np.empty((M,4))
    tol=32.*_RND*N
    pos=np.arange(N)
    for j in range(M):
        total=0.;q=0.;rt=0.;ht=0.
        s=0.;v=0.;r=0.;h=0.
        for i in range(N):
            pos[i]=i
            w=x[j,i]
            total+=w;q+=w*w;rt+=rank[j,i];ht+=old[j,i]
            if i<n:
                s+=w;v+=w*w;r+=rank[j,i];h+=old[j,i]
        f=_welch(s,v,total,q,n,m)
        obs[j,0]=s;obs[j,1]=r;obs[j,2]=f;obs[j,3]=h
        for b in range(B):
            a=0.;c=0.;d=0.;e=0.
            for i in range(k):
                if exact:
                    ii=combos[b,i]
                else:
                    # From any current permutation, partial Fisher-Yates
                    # returns a fresh uniform k-subset, with no resets needed.
                    pick=np.random.randint(i,N)
                    ii=pos[pick]
                    pos[pick]=pos[i];pos[i]=ii
                w=x[j,ii]
                a+=w;c+=w*w;d+=rank[j,ii];e+=old[j,ii]
            if n>m:a=total-a;c=q-c;d=rt-d;e=ht-e
            g=_welch(a,c,total,q,n,m)
            out[j,0]+=int(a>=s-tol)
            out[j,1]+=int(d>=r)
            out[j,2]+=_ge(g,f,tol)
            out[j,3]+=int(e>=h-tol)
    return out,obs

def _panel(test,reference,draws,exact_limit,seed,old_test=None,old_reference=None):
    """Vectorized evaluation for independent rows. Public entry is score_test."""
    x=_real(test,2);y=_real(reference,2)
    if len(x)!=len(y):raise ValueError('Mismatched number of groups')
    n=x.shape[1];m=y.shape[1];N=n+m
    pool=np.concatenate((x,y),axis=1)
    old=pool
    if old_test is not None or old_reference is not None:
        u=_real(old_test,2);v=_real(old_reference,2)
        if u.shape!=x.shape or v.shape!=y.shape:raise ValueError('Inconsistent controls')
        old=np.concatenate((u,v),axis=1)
    ranks=np.ascontiguousarray(rankdata(pool,axis=1,method='average'),dtype=float)
    ways=math.comb(N,n)
    combos=np.empty((0,0),dtype=np.int64)
    if ways<=exact_limit:
        combos=np.asarray(list(itertools.combinations(range(N),min(n,m))),dtype=np.int64)
    norm=_norm(pool)
    h=norm if old is pool else _norm(old)
    nums,obs=_draw_all(norm,ranks,h,n,draws,seed,combos)
    den=ways if len(combos) else draws+1
    if not ((1<=nums).all() and (nums<=den).all()):
        raise ArithmeticError('Unexpected permutation count')
    return nums,den,obs

@njit
def _draw_layers(x,counts,draws,seed):
    """Columns within each stratum are [target, reference]."""
    np.random.seed(seed)
    M,N=x.shape
    pos=np.arange(N)
    out=np.ones(M,np.int64)
    tol=32.*_RND*N
    for row in range(M):
        start=0;obs=0.
        # Sampling the smaller group gives the same ordering after a sign flip.
        for j in range(len(counts)):
            n,m=counts[j,0],counts[j,1]
            for i in range(n+m):
                pos[start+i]=start+i
                if n<=m and i<n:obs+=x[row,start+i]
                elif n>m and i>=n:obs-=x[row,start+i]
            start+=n+m
        for b in range(draws):
            start=0;stat=0.
            for j in range(len(counts)):
                n,m=counts[j,0],counts[j,1]
                sign=1. if n<=m else -1.
                for i in range(start,start+min(m,n)):
                    pick=np.random.randint(i,start+n+m)
                    ii=pos[pick]
                    pos[pick]=pos[i];pos[i]=ii
                    stat+=sign*x[row,ii]
                start+=n+m
            out[row]+=int(stat>=obs-tol)
    return out

def _layer_panel(pool,counts,draws,exact_limit,seed):
    x=_norm(_real(pool,2))
    counts=np.asarray(counts,dtype=np.int64)
    if counts.ndim!=2 or counts.shape[1]!=2 or (counts<0).any() or counts.sum()!=x.shape[1]:
        raise ValueError('Invalid stratum counts')
    ways=math.prod(math.comb(int(n+m),int(n)) for n,m in counts)
    if ways>exact_limit:
        return _draw_layers(x,counts,draws,seed),draws+1,ways
    # Enumerate the smaller label in each stratum, using negative weights
    # for controls when n > m. Unmatched strata always contribute zero.
    parts=[];start=0
    obs=np.zeros(len(x))
    for n,m in counts:
        if n*m:
            if n<=m:obs+=x[:,start:start+n].sum(1)
            else:obs-=x[:,start+n:start+n+m].sum(1)
            choices=itertools.combinations(range(start,start+n+m),min(n,m))
            sign=1. if n<=m else -1.
            parts.append([sign*x[:,c].sum(1) for c in choices])
        start+=n+m
    nums=np.zeros(len(x),dtype=np.int64)
    for choice in itertools.product(*parts):
        nums+=sum(choice)>=obs-32.*_RND*x.shape[1]
    return nums,ways,ways

def _layer_data(x,y,strata):
    lt,lr=map(np.asarray,strata)
    if lt.shape!=x.shape or lr.shape!=y.shape:
        raise ValueError('Expected one stratum label per observation')
    if (lt.dtype.kind in 'US')!=(lr.dtype.kind in 'US'):
        raise ValueError('Do not mix numeric and string stratum labels')
    labels=np.concatenate((lt,lr))
    if labels.dtype.kind not in 'biufUS' or (labels.dtype.kind in 'f' and not np.isfinite(labels).all()):
        raise ValueError('Use finite numeric or string stratum labels')
    keys,inv=np.unique(labels,return_inverse=True)
    parts=[];counts=[];effect=0.
    for j in range(len(keys)):
        t=x[inv[:len(x)]==j];r=y[inv[len(x):]==j]
        n,m=len(t),len(r)
        if not n*m:continue
        parts.extend((t,r));counts.append((n,m))
        effect+=(n*m/(n+m))*(t.mean()-r.mean())
    return parts,counts,effect,len(keys)-len(counts)

def score_test(test,reference,*,statistic='mean',strata=None,draws=999,
               seed=None,exact_limit=5000,alpha=.05):
    """Right-tail permutation p-value for fixed scalar scores.

    Pass independent, matched negative controls as reference. Under the null,
    observations must be label-exchangeable within each stratum. strata=(u,v)
    fixes the target and control counts in each known stratum. Unmatched
    strata cannot identify a contrast and contribute zero. The default uses
    a fresh Monte Carlo seed; specify a fixed independent seed to replay.
    """
    x=_real(test,1);y=_real(reference,1)
    d,e,s=_options(draws,exact_limit,seed)
    if not 0.<alpha<1.:raise ValueError('Require 0 < alpha < 1')
    if statistic not in _METHODS[:3]:raise ValueError('Use mean, rank or student')
    n,m=len(x),len(y)
    if statistic=='student' and min(n,m)<2:raise ValueError('Student requires two observations per arm')
    if strata is None:
        ways=math.comb(n+m,n)
        nums,den,obs=_panel(x[None,:],y[None,:],d,e,s)
        col=_METHODS.index(statistic)
        num=int(nums[0,col])
        effect=float(x.mean()-y.mean() if col==0 else obs[0,col])
        active=1;dropped=0
    else:
        if statistic!='mean':raise ValueError('Stratified tests use weighted mean differences')
        parts,counts,effect,dropped=_layer_data(x,y,strata)
        active=len(counts)
        if active:
            nums,den,ways=_layer_panel(np.concatenate(parts)[None,:],counts,d,e,s)
            num=int(nums[0])
        else:num=den=ways=1
    p=num/den
    exact=ways<=e or not active
    return dict(n=n,m=m,statistic=statistic,observed=float(effect),pvalue=p,
                alpha=float(alpha),reject=bool(p<=alpha),numerator=num,
                denominator=den,mode='exact' if exact else 'monte_carlo',
                assignments=ways,seed=None if exact else s,
                matched_strata=active,unmatched_strata=dropped)

def waveform_test(test,reference,eps,lam,**kwargs):
    """Score a pair of real displacement batches, (records,192) or (records,12,16)."""
    import window_fast
    if not (np.isfinite(eps) and eps>0 and np.isfinite(lam) and lam>0):
        raise ValueError('Expected finite positive eps and lam')
    def batch(y):
        y=np.asarray(y)
        if y.ndim not in (2,3) or y.shape[1:] not in ((192,),(12,16)):
            raise ValueError('Expected (records, 192) or (records, 12, 16)')
        return _real(y,y.ndim).reshape(-1,192)
    x,y=batch(test),batch(reference)
    z=window_fast.predict_compiled(np.concatenate([x,y]),float(eps),float(lam))
    return score_test(z[:len(x)],z[len(x):],**kwargs)

def calibrate_reusable(negative_groups,*,alpha=.05,confidence=.95):
    """Order-statistic tolerance rule for a fixed archive of iid negative groups.

    Supply one row per independent group and one scalar score per record.
    Returns available=False if no finite order statistic can certify the target.
    This is a one-detector confidence statement, not a guarantee over a search.
    """
    v=_real(negative_groups,2)
    if not (0.<alpha<1. and 0.<confidence<1.):
        raise ValueError('Require both alpha and confidence strictly between 0 and 1')
    M,n=v.shape
    delta=1.-confidence
    need=math.ceil(math.log(delta)/math.log1p(-alpha))
    while need>1 and binom.cdf(0,need-1,alpha)<=delta:need-=1
    while binom.cdf(0,need,alpha)>delta:need+=1
    # Largest k with Pr[Bin(M,alpha) < k] <= 1-confidence.
    lo,hi=0,M+1
    while hi-lo>1:
        mid=(lo+hi)//2
        if binom.cdf(mid-1,M,alpha)<=delta:lo=mid
        else:hi=mid
    k=lo
    cutoff=float(np.sort(v.mean(1))[-k]) if k else None
    upper=float(beta.ppf(confidence,k,M-k+1)) if k else None
    return dict(groups=M,n=n,min_groups=need,alpha=alpha,confidence=confidence,
                rank=k,available=bool(k),threshold=cutoff,upper_fpr=upper)

def frozen_decision(test,calibration):
    """Apply a precomputed tolerance rule to one new group. Strict exceedance."""
    x=_real(test,1)
    if len(x)!=calibration['n']:raise ValueError('Mismatched group size')
    if not calibration['available']:raise ValueError('Too few independent negative groups')
    obs=float(x.mean())
    return dict(observed=obs,threshold=calibration['threshold'],
                reject=bool(obs>calibration['threshold']))
