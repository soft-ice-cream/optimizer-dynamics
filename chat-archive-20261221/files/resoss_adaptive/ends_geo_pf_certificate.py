"""Independent observation-only comparisons and information bounds.

Four static budgets, one genuine retained trajectory, exact normalized
guide densities. Results are conditional on the gate trained in each cell.
See results/ends_geo_pf_certificate_protocol.md before running.
"""
from common import np,sys,time,save,table,ci
from math import gcd
from scipy.stats import ttest_1samp,t as student,rankdata
from paired_stats import adjust
from period_core import draws
from ends_geo_dev import DESIGN
from ends_geo_study import predict as estimate
from ends_geo_bound import gain,reward,omit,posterior
from ends_geo_bound_moments import moments,hermite
import ends_geo_pf_smooth as sm
import ends_geo_pf_gate as gate
import ends_geo_pf_laplace as lap
import ends_geo_quadrature as quad

PRIMARY=('q22_base','l21_base','blend_base','gate_base','blend_q22','gate_blend',
         'bank_gain','mixed_gain')
LONG=('q33_q22','l22_l21','fine_blend','leave_fine')
DIAG=('projection','hard_projection','hard_score','moment_error')
QUALITY=tuple(m+'_gain_'+k for k in ('blend','gate','fine')for m in ('auc','accuracy','brier'))

def quality(z,r):
    n=len(z)
    rank=rankdata(z,method='average')
    s=np.tanh(z)
    return dict(auc=.5+r*(2.*rank-n-1.)/(n-1.),
                accuracy=.5*(1.+r*np.sign(z)),brier=.25*(1.-2.*s*r+s*s))

def check_quality():
    rng=np.random.default_rng(3008718000)
    rows=[]
    for n in (4,12,128):
        for k in range(4):
            z=np.round(rng.normal(size=n),k)
            r=rng.uniform(-1.,1.,n)
            sign=np.sign(z[:,None]-z[None,:])
            off=~np.eye(n,dtype=bool)
            ref=.5+.5*np.mean(((r[:,None]-r[None,:])*sign)[off])
            p=.5*(1.+r);pred=.5*(1.+np.tanh(z))
            b=p*(1.-pred)**2+(1.-p)*pred**2
            a=np.where(z>0.,p,np.where(z<0.,1.-p,.5))
            q=quality(z,r)
            err=max(abs(ref-q['auc'].mean()),np.max(abs(b-q['brier'])),np.max(abs(a-q['accuracy'])))
            assert err<1.e-12
            rows.append(dict(n=n,rounding=k,error=err))
    save('ends_geo_pf_certificate_quality_check',rows)

def setup(i):
    m,K,c=DESIGN[i]
    if c==8.64:return dict(count=257,pool=32,steps=4)
    if K==48:return dict(count=17,pool=12,steps=2)
    if c==1.:return dict(count=65,pool=32,steps=4)
    return dict(count=33,pool=12,steps=2)

def train(i,dev=False):
    m,K,c=DESIGN[i];tau=c/K
    rows=[]
    n=32 if dev else 128
    seed=3008720000+1000*i if dev else 3044000000+100000*i
    t0=time.perf_counter()
    for j in range(1 if dev else 16):
        d=draws(n,K,m,seed+100*j)
        y,M,r=sm.labels(d,m,tau,seed+100*j+1,sweeps=2,chunk=64)
        assert np.all(M==1.)
        f,X=gate.inputs(y,m,tau)
        rows.append((f,X,r))
    f,X,r=[np.concatenate(q,axis=0)for q in zip(*rows)]
    t1=time.perf_counter()
    beta=gate.fit(f,X,r)
    t2=time.perf_counter()
    return beta,dict(i=i,m=m,K=K,c=c,n=len(r),seed=seed,seconds_inputs=t1-t0,
                     seconds_fit=t2-t1,**{f'b{j}':v for j,v in enumerate(beta)})

def predictors(y,m,tau,beta):
    t0=time.perf_counter()
    f,X=gate.inputs(y,m,tau)
    t1=time.perf_counter()
    long=y.shape[1]*tau>1.01
    vals=dict(base=f[:,0]if long else estimate('local',y,m,tau),q22=f[:,1],l21=f[:,2],
              blend=gate.blend(f,base=1),gate=gate.predict(beta,f,X))
    t2=time.perf_counter()
    if long:
        a=np.clip(quad.predict(y,m,tau,clock=4,detune=9,thermal=3,sensor=3,prior_order=7),-10.,10.)
        b=np.clip(lap.predict(y,m,tau,sensor=2),-10.,10.)
        v=np.arctanh(.55*np.tanh(a)+.45*np.tanh(b))
        vals.update(q33=a,l22=b,fine=v)
    t3=time.perf_counter()
    v={k:np.clip(q,-10.,10.)for k,q in vals.items()}
    scale=1.e6/len(y)
    return v,dict(us_inputs=scale*(t1-t0),us_readout=scale*(t2-t1),us_fine=scale*(t3-t2))

def batch(i,u,beta,dev=False):
    m,K,c=DESIGN[i];tau=c/K
    pars=setup(i);N=pars['count'];D=pars['pool']
    seed=3008720000+1000*i+100 if dev else 3046000000+100000*i+100*u
    n=4 if dev else 128
    data=draws(n,K,m,seed)
    tic=time.perf_counter()
    b=sm.bank(data,m,tau,seed+1,count=N,pool=D,sweeps=2,
              chunk=max(1,min(64,2048//(N*K))))
    t1=time.perf_counter()
    fs,cost=predictors(b['y'],m,tau,beta)
    ref=fs['fine']if c==8.64 else fs['base']
    t2=time.perf_counter()
    bank=dict(logw=b['logw'],label=b['signs'],M=b['M'])
    r=b['label'];single=b['raw'];hard=b['anchor_sign']
    p=b['weights']
    nine=posterior(bank,9)[0]
    strides=tuple(v for v in (1,3,7)if gcd(v,N)==1)
    q=moments(bank,groups=4,steps=pars['steps'],strides=strides)
    mix=abs(ref)<=.75
    U=gain(r)
    gap=U-reward(ref,r)
    gap4=hermite(q,ref,clip=.75)
    main=np.where(mix,gap4,gap)
    lower=reward(ref,np.where(mix,q[:,0],r))
    upper=lower+main
    vals=dict(base_score=reward(fs['base'],r),ref_score=reward(ref,r),main_lower=lower,
              main_upper=upper,main_gap=main,jensen=gap,moment=gap4,
              use_moment=mix.astype(float),neff=b['neff'],stay=p[:,0],
              single_gap=gain(single)-reward(ref,single),
              nine_gap=gain(nine)-reward(ref,nine),bank_gain=gain(single)-U,
              mixed_gain=U-upper,projection=(r-single)*r,hard_projection=(r-hard)*r,
              hard_score=(r-hard)*ref,moment_error=(q[:,0]-r)*ref)
    for name,z in fs.items():
        v=reward(z,r)
        vals['score_'+name]=v
        vals['hard_'+name]=reward(z,hard)
        vals['paired_'+name]=v-vals['base_score']
        vals['paired_hard_'+name]=reward(z,hard)-reward(fs['base'],hard)
        for pre,y in (('',r),('hard_',hard)):
            for metric,v in quality(z,y).items():
                vals[pre+metric+'_'+name]=v
                direction=-1. if metric=='brier' else 1.
                if name in ('blend','gate','fine'):
                    vals[pre+metric+'_gain_'+name]=direction*(v-vals[pre+metric+'_base'])
    for key in (*PRIMARY[:6],*(LONG[:3] if c==8.64 else ())):
        a,bname=key.split('_')
        vals[key]=vals['score_'+a]-vals['score_'+bname]
    f=omit(bank,ref,shrink=8.,strength=.25,clip=10.)
    loo=(p*reward(f,bank['label'])).sum(1)
    vals.update(score_leave=loo,leave_ref=loo-vals['ref_score'])
    if c==8.64:vals['leave_fine']=vals['leave_ref']
    if np.min(gap)<-1.e-9 or not np.all(b['M']==1.):
        raise ArithmeticError('Invalid posterior reward.')
    t3=time.perf_counter()
    out=dict(i=i,m=m,K=K,c=c,u=u,seed=seed,n=n,**pars)
    out.update({k:float(v.mean())for k,v in vals.items()})
    out.update(cost,us_bank=(t1-tic)*1.e6/n,us_statistics=(t3-t2)*1.e6/n)
    if not np.isfinite(list(out.values())).all():raise ArithmeticError('Nonfinite estimate.')
    return out

def check():
    check_quality()
    for i in (0,2,3,6,9,12,15):
        b,_=train(i,True)
        t=batch(i,0,b,True)
        print('check',i,*[float('%.4g'%t[k])for k in ('main_lower','main_gap','us_bank','us_inputs')],
              flush=True)

def run(*indices):
    ids=indices or range(len(DESIGN))
    if any(i<0 or i>=len(DESIGN)for i in ids):raise ValueError('Bad design.')
    for i in ids:
        tic=time.perf_counter()
        beta,q=train(i)
        save(f'ends_geo_pf_certificate_fit_{i}',[q])
        print('fit',i,round(time.perf_counter()-tic,1),flush=True)
        rows=[]
        for j in range(32):
            rows.append(batch(i,j,beta))
            if (j+1)%4==0:
                save(f'ends_geo_pf_certificate_{i}',rows)
                if i<3 and (j+1)%8==0:print('progress',i,j+1,round(time.perf_counter()-tic,1),flush=True)
        def summary(key):
            x=np.array([t[key]for t in rows])
            return '%.4g/%.2g'%(x.mean(),x.std(ddof=1)/np.sqrt(len(x)))
        print('done',i,*DESIGN[i],round(time.perf_counter()-tic,1),
              *[summary(k)for k in ('main_lower','main_gap','jensen','blend_base','gate_base','leave_ref')],
              flush=True)
    if not indices:report()

def report():
    estimates=[];tests=[];ranges=[];fits=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        rows=table(f'ends_geo_pf_certificate_{i}')
        fit=table(f'ends_geo_pf_certificate_fit_{i}')[0]
        fits.append(fit)
        assert len(rows)==32 and int(fit['n'])==2048 and int(fit['i'])==i
        assert int(fit['seed'])==3044000000+100000*i
        assert np.isfinite([float(q)for q in fit.values()]).all()
        for j in range(16):
            for a in (0,1):
                q=int(fit['seed'])+100*j+a
                assert q not in seeds
                seeds.add(q)
        for j,x in enumerate(rows):
            assert (int(x['i']),int(x['m']),int(x['K']),float(x['c']),int(x['u']))==(i,m,K,c,j)
            assert int(x['n'])==128 and all(int(x[k])==v for k,v in setup(i).items())
            seed=3046000000+i*100000+j*100
            assert int(x['seed'])==seed
            for offset in (0,1):
                assert seed+offset not in seeds
                seeds.add(seed+offset)
        data={k:np.array([float(t[k])for t in rows])for k in list(rows[0])[10:]}
        for k,v in data.items():
            assert np.isfinite(v).all()
            mu,lo,hi=ci(v);se=v.std(ddof=1)/np.sqrt(len(v))
            row=dict(i=i,m=m,K=K,c=c,key=k,mean=mu,se=se,lo=lo,hi=hi,
                     n=len(v),wins=int(np.sum(v>0.)))
            estimates.append(row)
            if k in PRIMARY+LONG+DIAG+QUALITY:
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                tests.append(dict(**row,p=p,primary=1,holm=0.,
                                  family='quality' if k in QUALITY else ('diagnostic'if k in DIAG else'primary')))
        n=len(rows)
        crit=student.ppf(1.-.05/18.,n-1)
        joint=student.ppf(1.-.05/36.,n-1)
        se=lambda k:data[k].std(ddof=1)/np.sqrt(n)
        mean=lambda k:data[k].mean()
        lower=mean('main_lower')
        gap=mean('main_gap')
        assert abs(lower+gap-mean('main_upper'))<1.e-12
        low=lower-joint*se('main_lower');high=gap+joint*se('main_gap')
        ranges.append(dict(i=i,m=m,K=K,c=c,method='fine'if c==8.64 else'base',**setup(i),
              lower=lower,upper=lower+gap,gap=gap,gap_se=se('main_gap'),
              one_sided_18=gap+crit*se('main_gap'),simultaneous_low=low,simultaneous_high=high,
              conservative_fraction=low/(low+high)if low>0. and high>=0. else -1.,
              jensen=mean('jensen'),moment=mean('moment'),stay=mean('stay'),neff=mean('neff')))
    assert len(seeds)==18*48*2
    for family,keys,total in (('primary',PRIMARY+LONG,156),('diagnostic',DIAG,72),('quality',QUALITY,117)):
        subset=[q for q in tests if q['family']==family]
        assert adjust(subset)==total
        assert np.isfinite([q['p']for q in subset]).all()
        for k in keys:
            ss=[q for q in subset if q['key']==k and q['holm']<.05]
            print(family,k,sum(q['mean']>0 for q in ss),sum(q['mean']<0 for q in ss))
    save('ends_geo_pf_certificate_fits',fits)
    save('ends_geo_pf_certificate_estimates',estimates)
    save('ends_geo_pf_certificate_tests',tests)
    save('ends_geo_pf_certificate_ranges',ranges)

if __name__=='__main__':{'check':check,'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
