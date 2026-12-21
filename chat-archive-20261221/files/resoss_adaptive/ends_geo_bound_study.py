"""Confirmation study pre-specified in results/ends_geo_bound_protocol.md."""
from common import np,save,table,time,ci,sys
from period_core import draws
from ends_geo_dev import DESIGN
from ends_geo_study import predict as estimate
import ends_geo_bound as bound
import ends_geo_bound_moments as moments
import ends_geo_bound_refine as readout
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest,t as student

PRIMARY=('mechanism','pool_gain','moment_gain','deployed','certificate')
DIAGNOSTICS=('mass_error','plant_error','bank_error','projection','moment_error')

def batches(i):return 48 if DESIGN[i][2] in (.03,.1)else 32

def parameters(i):
    m,K,c=DESIGN[i]
    if c==8.64:guide='tangent'
    elif c==1. and K==12:guide='center'
    else:guide='nonlinear'
    return dict(guide=guide,pool=12 if c>=1. else (8 if c==.36 else 4),
                count=49 if K==12 else 25)

def base(y,m,tau):
    return np.clip(estimate('implicit' if y.shape[1]*tau>1.01 else 'local',y,m,tau),-10.,10.)

def train(i,*,dev=False):
    m,K,c=DESIGN[i];tau=c/K
    start=time.perf_counter()
    data=[]
    n=32 if dev else 128
    for u in range(1 if dev else 16):
        seed=(3008300000 if dev else 3020000000)+i*(1000 if dev else 100000)+100*u
        d=draws(n,K,m,seed)
        b=bound.bank(d,m,tau,seed+1,guide='nonlinear',count=17,pool=4)
        f,X=readout.inputs(b['y'],m,tau)
        label=bound.posterior(b)[0]
        data.append((f,X,label,b['M']))
    a=[np.concatenate(z,axis=0)for z in zip(*data)]
    beta=readout.fit(*a)
    if not np.isfinite(beta).all():raise ArithmeticError('Invalid fitted coefficients.')
    row=dict(i=i,m=m,K=K,c=c,n=len(a[0]),seconds=time.perf_counter()-start,
             **{f'b{j}':v for j,v in enumerate(beta)})
    return beta,row

def mechanism(d,m,tau,seed):
    ans=[]
    for mode,strength in (('none',0.),('free',1.)):
        b=bound.bank(d,m,tau,seed,count=9,pool=4,guide='nonlinear',mode=mode,strength=strength)
        f=base(b['y'],m,tau)
        r=bound.posterior(b)[0]
        ans.append(b['M']*(bound.gain(r)-bound.reward(f,r)))
    return ans

def batch(i,u,beta,*,dev=False):
    m,K,c=DESIGN[i];tau=c/K
    n=24 if dev else 128
    seed=(3008340000 if dev else 3030000000)+i*(1000 if dev else 100000)+100*u
    config=parameters(i)
    d=draws(n,K,m,seed)
    start=time.perf_counter()
    b=bound.bank(d,m,tau,seed+1,**config)
    t1=time.perf_counter()
    f,X=readout.inputs(b['y'],m,tau)
    psi,new=readout.apply(f,X,beta)
    t2=time.perf_counter()
    row=dict(i=i,m=m,K=K,c=c,n=n,u=u,seed=seed,**config)
    M=b['M'];raw=b['raw']
    r,pi=bound.posterior(b)
    q=moments.moments(b,groups=4,steps=3,strides=(1,3,11))
    r4=q[:,0]
    lower=M*bound.reward(f,r)
    upper=M*bound.gain(r)
    gap=upper-lower
    gap4=M*moments.hermite(q,f,clip=.75)
    lower4=M*bound.reward(f,r4)
    single=M*(bound.gain(raw)-bound.reward(f,raw))
    cert,cal=moments.correction(f,r,psi)
    direct=M*bound.reward(new,r)
    actual=direct-lower
    if max(np.max(abs(cal-new)),np.max(M*cert-actual),-np.min(gap))>1.e-9:
        raise ArithmeticError('Invalid pointwise reward certificate.')
    heldout=bound.omit(b,f,shrink=8.)
    loo=M*(pi*bound.reward(heldout,b['label'])).sum(1)
    t3=time.perf_counter()
    none,with_transport=mechanism(d,m,tau,seed+2)
    t4=time.perf_counter()
    vals=dict(lower=lower,lower4=lower4,actual_lower=direct,hard=M*bound.reward(f,b['anchor_sign']),
           upper=upper,upper4=lower4+gap4,gap=gap,moment_gap=gap4,
           main_gap=gap4 if c<=.36 else gap,main_lower=lower4 if c<=.36 else lower,
           main_upper=lower4+gap4 if c<=.36 else upper,single=single,
           plain9=none,transport9=with_transport,mechanism=none-with_transport,
           pool_gain=single-gap,moment_gain=gap-gap4,deployed=actual,certificate=M*cert,
           loo=loo,loo_change=loo-lower,mass_error=M-1.,plant_error=M*(raw-b['anchor_sign'])*f,
           bank_error=M*(r-raw)*f,projection=M*(r-raw)*r,moment_error=M*(r4-r)*f,
           posterior_stay=M*pi[:,0],ess=M/(pi*pi).sum(1),
           no_support=1.-np.isfinite(b['logw'][:,1:]).mean(1),
           main_corrected_gap=(gap4 if c<=.36 else gap)-actual)
    row.update({k:float(np.mean(z))for k,z in vals.items()})
    row.update(replay=b['replay'].max(),bridge=b['bridge_error'],teacher_us=(t1-start)*1.e6/n,
             readout_us=(t2-t1)*1.e6/n,stats_us=(t3-t2)*1.e6/n,ablation_us=(t4-t3)*1.e6/n,
             max_mass=M.max(),max_logit=abs(f).max(),max_kl=gap.max())
    if not np.isfinite([v for k,v in row.items()if k!='guide']).all():
        raise ArithmeticError('Nonfinite study result.')
    return row

def check():
    for i in (0,3,6,9,12,15):
        beta,_=train(i,dev=True)
        b=batch(i,0,beta,dev=True)
        print('dev',i,*[f"{k}={b[k]:.4g}"for k in ('lower','gap','moment_gap','certificate')],flush=True)

def run(start=0):
    if not 0<=start<len(DESIGN):raise ValueError('Bad starting design.')
    for i in range(start,len(DESIGN)):
        t=time.perf_counter()
        beta,b=train(i)
        save(f'ends_geo_bound_fit_{i}',[b])
        rows=[]
        for u in range(batches(i)):
            rows.append(batch(i,u,beta))
            if (u+1)%8==0:save(f'ends_geo_bound_test_{i}',rows)
        save(f'ends_geo_bound_test_{i}',rows)
        def calc(k):
            v=np.array([x[k]for x in rows])
            return f"{k} {v.mean():.5g}/{v.std(ddof=1)/np.sqrt(len(v)):.2g}"
        print(i,*DESIGN[i],round(time.perf_counter()-t,1),
              *[calc(k)for k in ('lower','gap','moment_gap','deployed','plain9','transport9')],flush=True)
    report()

def report():
    rows=[];tests=[];ranges=[];fits=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        group=table(f'ends_geo_bound_test_{i}')
        assert [int(x['u'])for x in group]==list(range(batches(i)))
        fit=table(f'ends_geo_bound_fit_{i}')[0]
        assert int(fit['n'])==2048 and int(fit['i'])==i
        fits.append(fit)
        for j,x in enumerate(group):
            assert (int(x['i']),int(x['m']),int(x['K']),float(x['c']),int(x['n']))==(i,m,K,c,128)
            assert int(x['seed'])==3030000000+100000*i+100*j
            assert int(x['seed'])not in seeds
            seeds.add(int(x['seed']))
            assert all(str(x[k])==str(v)for k,v in parameters(i).items())
        data={k:np.array([float(x[k])for x in group])for k in list(group[0])[10:]}
        for k,d in data.items():
            mu,lo,hi=ci(d)
            se=d.std(ddof=1)/np.sqrt(len(d))
            rows.append(dict(i=i,m=m,K=K,c=c,key=k,mean=mu,lo=lo,hi=hi,se=se,
                             median=np.median(d),maximum=np.max(d)))
            if k in PRIMARY+DIAGNOSTICS:
                p=ttest_1samp(d,0.).pvalue if se>1.e-15 else float(abs(mu)<1.e-15)
                nz=int((d!=0.).sum());wins=int((d>0.).sum())
                sign=binomtest(wins,nz).pvalue if nz else 1.
                tests.append(dict(i=i,m=m,K=K,c=c,key=k,mean=mu,lo=lo,hi=hi,
                      plus=wins,batches=len(d),p=p,sign=sign,holm='',holm_sign='',
                      family='primary'if k in PRIMARY else'diagnostic',primary=1))
        n=len(group)
        crit=student.ppf(1.-.05/18.,n-1)
        joint=student.ppf(1.-.05/36.,n-1)
        se=lambda k:data[k].std(ddof=1)/np.sqrt(n)
        avg=lambda k:data[k].mean()
        gap=avg('main_gap')
        base=avg('main_lower')
        upper=avg('main_upper')
        assert abs(base+gap-upper)<1.e-10
        delta=gap+crit*se('main_gap')
        lower=base-joint*se('main_lower')
        high=gap+joint*se('main_gap')
        ranges.append(dict(i=i,m=m,K=K,c=c,records=128*n,
              method='moment' if c<=.36 else'Jensen',
              lower=base,upper=upper,gap=gap,one_sided_18=delta,
              simultaneous_low=lower,simultaneous_gap=high,
              conservative_fraction=lower/(lower+high) if lower>0. and high>=0. else -1.,
              relative_gap=gap/upper,precision=se('main_gap')))
    assert len(seeds)==sum(batches(i)for i in range(len(DESIGN)))
    for family in ('primary','diagnostic'):
        seq=[z for z in tests if z['family']==family]
        assert adjust(seq)==90
        sg=[dict(x,p=x['sign'])for x in seq]
        assert adjust(sg)==90
        for a,b in zip(seq,sg):a.update(holm_sign=b['holm'])
        for k in (PRIMARY if family=='primary'else DIAGNOSTICS):
            d=[q for q in seq if q['key']==k]
            print(family,k,*[sum(x[t]<.05 and x['mean']*z>0 for x in d)
                      for t in ('holm','holm_sign')for z in (1.,-1.)])
    save('ends_geo_bound_fits',fits)
    save('ends_geo_bound_estimates',rows)
    save('ends_geo_bound_comparisons',tests)
    save('ends_geo_bound_ranges',ranges)

if __name__=='__main__':{'check':check,'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
