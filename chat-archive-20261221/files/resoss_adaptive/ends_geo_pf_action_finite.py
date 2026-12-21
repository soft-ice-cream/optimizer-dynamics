"""Distribution-free finite-record check on preconstructed selective rules.

Conditional on the independent score pilot, the registered actions are fixed.
Each fixed action is checked by binomial and bounded random-variable tails.
The full-amplitude upper bound uses a conditional posterior label and convexity.
"""
from common import np,save,table
from scipy.special import xlogy
from scipy.stats import beta
from ends_geo_dev import DESIGN
from ends_geo_pf_action import BUDGETS,LEVELS,MODES
from ends_geo_bound import reward

DUAL=np.r_[0.,np.exp2(np.arange(-3.,10.01,.125))]
NAMES=('q','u')
TOTAL=len(DESIGN)*len(LEVELS)*(len(BUDGETS)*len(MODES)*4+len(NAMES))
DELTA=.05/TOTAL

def upper(x,n,delta=DELTA):
    """Upper Chernoff inversion for independent [0,1] variables."""
    if n<=0:return 1.
    if x<-1.e-10 or x>1.+1.e-10 or delta<=0. or delta>=1.:
        raise ValueError('Bad empirical mean or tail.')
    x=np.clip(x,0.,1.)
    if x>=1.:return 1.
    a=x;b=1.
    target=-np.log(delta)/n
    base=xlogy(x,x)+xlogy(1.-x,1.-x)
    for _ in range(64):
        t=(a+b)*.5
        if t>=1.:break
        rel=base-xlogy(x,t)-xlogy(1.-x,1.-t)
        if rel>target:b=t
        else:a=t
    return min(1.,b+1.e-12)

def lower(x,n,delta=DELTA):return 1.-upper(1.-x,n,delta)
def cp_lo(k,n,delta=DELTA):
    return max(0.,beta.ppf(delta,k,n-k+1)-1.e-12)if k else 0.
def cp_hi(k,n,delta=DELTA):
    return min(1.,beta.isf(delta,k+1,n-k)+1.e-12)if k<n else 1.

def cap(level,pilot,posterior,goal):
    """Any full update at both constraints. The pilot fixes the multiplier."""
    p=.5*(1.-abs(np.tanh(pilot)))
    r=level/3.
    k=0. if goal=='q'else 4.
    opt=1.+DUAL[:,None]*r-(DUAL[:,None]+k)*p[None]
    fitted=DUAL[np.argmin(np.maximum(0.,opt).mean(1))]
    z=.5*(1.-abs(posterior))
    bound=1.+fitted*r
    x=np.maximum(0.,bound-(fitted+k)*z)
    return dict(mult=fitted,mean=x.mean(),high=min(1.,bound*upper(x.mean()/bound,len(x))))

def observations(f,hard,row):
    z=abs(np.tanh(f))
    take=z>=float(row['threshold'])
    t=1. if row['mode']=='endpoint'else float(row['damp'])
    amount=np.full_like(z,t)if row['mode']=='endpoint'else z*t
    wrong=(f*hard<0.)&take
    if np.any(f[take]==0.):raise ArithmeticError('The deployed threshold must exclude ties at zero.')
    s=int(take.sum());k=int(wrong.sum())
    harm=np.sum(wrong*amount*(2.+amount))
    gain=np.sum(take*amount*(2.-amount)-4.*amount*wrong)
    return dict(n=len(f),accepted=s,mistakes=k,harm=harm,improvement=gain,tmax=t)

def bounds(q,level):
    n=int(q['n']);s=int(q['accepted']);k=int(q['mistakes'])
    t=float(q['tmax']);harm=float(q['harm']);util=float(q['improvement'])
    w=t*(2.+t)
    qlo=cp_lo(s,n)
    rhi=cp_hi(k,s)
    dhi=w*min(rhi,upper(harm/(w*s),s))if w*s>0 else 3.
    ulo=4.*t*lower((util/n+w)/(4.*t),n)-w if t>0. else 0.
    valid=qlo>0. and rhi<=level and dhi<=level and ulo>0.
    return dict(q_lower=qlo,prob_upper=rhi,damage_upper=dhi,benefit_lower=ulo,
                accepted_rate=s/n,error=k/s if s>0 else -1.,severity=harm/k if k>0 else -1.,
                damage=harm/s if s>0 else -1.,gain=util/n,valid=int(valid))

def generate(i,pilot,replays,plans):
    m,K,c=DESIGN[i]
    v=np.concatenate([q[3]for q in replays])
    f=np.concatenate([q[0]for q in replays])
    h=np.concatenate([q[1]for q in replays])
    old=table(f'ends_geo_pf_certificate_{i}')
    ref='fine'if c==8.64 else'base'
    check=max(abs(reward(q[0],q[1]).mean()-
                  float(old[u]['hard_'+ref]))for u,q in enumerate(replays))
    # Hard-score recovery is already checked by the caller. The posterior
    # draw here is recomputed with its own registered number of candidates.
    assert len(v)==len(h)==len(f)==4096 and max(abs(v))<=1. and check<1.e-9
    summaries=[]
    for level in LEVELS:
        z=dict(i=i,m=m,K=K,c=c,n=len(v),level=level,N=9 if c==8.64 else 1,check=check,
               soft_gain=reward(f,v).mean(),hard_gain=reward(f,h).mean(),
               projection=np.mean((v-h)*f),conditional=np.mean((v-h)*v))
        for goal in NAMES:
            vals=cap(level,pilot,v,goal)
            z.update({goal+'_'+k:t for k,t in vals.items()})
        summaries.append(z)
    save(f'ends_geo_pf_action_ceiling_{i}',summaries)
    measurements=[observations(f,h,row)for row in plans]
    save(f'ends_geo_pf_action_count_{i}',measurements)

def report():
    ceilings=[];rows=[];best=[]
    for i,(m,K,c)in enumerate(DESIGN):
        plans=table(f'ends_geo_pf_action_plan_{i}')
        obs=table(f'ends_geo_pf_action_count_{i}')
        caps=table(f'ends_geo_pf_action_ceiling_{i}')
        assert len(plans)==len(obs)==len(LEVELS)*len(BUDGETS)*len(MODES)
        assert len(caps)==len(LEVELS)
        ceilings.extend(caps)
        for j,level in enumerate(LEVELS):
            top=caps[j]
            assert float(top['level'])==level and int(top['i'])==i and int(top['n'])==4096
            assert int(top['N'])==(9 if c==8.64 else 1)
            for plan,z in zip(plans,obs):
                if float(plan['level'])!=level:continue
                assert int(plan['i'])==i and int(z['n'])==4096
                summary=bounds(z,level)
                row=dict(i=i,m=m,K=K,c=c,mode=plan['mode'],level=level,budget=float(plan['budget']),
                         threshold=float(plan['threshold']),damp=float(plan['damp']),
                         total=TOTAL,delta=DELTA,**summary)
                row['full_coverage_cap']=float(top['q_high'])
                row['full_benefit_cap']=float(top['u_high'])
                row['q_dominates']=int(row['valid']and row['q_lower']>row['full_coverage_cap'])
                row['u_dominates']=int(row['valid']and row['benefit_lower']>row['full_benefit_cap'])
                rows.append(row)
            for mode in MODES:
                use=[q for q in rows if q['i']==i and q['level']==level and q['mode']==mode]
                key='benefit_lower'if mode=='benefit'else'q_lower'
                assert len(use)==len(BUDGETS)
                pick=max(use,key=lambda q:(q['valid'],q[key],q['benefit_lower']))
                best.append(pick)
    assert 4*len(rows)+2*len(ceilings)==TOTAL
    save('ends_geo_pf_action_ceiling',ceilings)
    save('ends_geo_pf_action_finite',rows)
    save('ends_geo_pf_action_finite_best',best)
    for mode in MODES:
        print('finite',mode,*[sum(q[k]for q in best if q['mode']==mode)
                         for k in ('valid','q_dominates','u_dominates')])

if __name__=='__main__':report()
