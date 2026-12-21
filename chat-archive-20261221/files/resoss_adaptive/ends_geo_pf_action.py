"""Selective endpoint updates with probability, severity and mean-loss bounds.

Uses an externally validated *population* KL budget. Pilot scores choose
a policy and dual parameters only; independent evaluation uses per-batch
estimates of that budget and the corresponding soft event envelopes.
"""
from common import np,ROOT,time,table,save,sys
from scipy.stats import t as student
from ends_geo_dev import DESIGN

LEVELS=(.10,.20)
BUDGETS=(1.e-6,1.e-4,5.e-4,.001,.003,.01,.02)
MODES=('endpoint','posterior','coverage','benefit')
DAMP=(.40,.55,.70,.85,1.)
THRESHOLD=np.r_[np.arange(.35,.951,.025),.97,.99]
ALPHA=np.exp2(np.arange(-8.,4.01,.25))
BETA=np.exp2(np.arange(-8.,5.01,.25))
DUAL=np.exp2(np.arange(-10.,4.01,.25))
DELTAS=('coverage','safe','damage','benefit','better_coverage','better_benefit')
OTHER=('upper_coverage','upper_benefit','wrong','harm','actual','amount')
KEYS=DELTAS+OTHER

def tilt(p,v):
    """Log Bernoulli MGF; v in [-32,64]."""
    return np.log1p(p*np.expm1(v))

def hard_upper(p,level):
    """Dual upper bounds covering every full-amplitude sign and selector."""
    r=min(level,level/3.)
    B=BETA[:,None]
    t=DUAL[None,:]
    cost=B*r+tilt(p[None,:],-B)
    result=[]
    for goal in ('coverage','benefit'):
        base=1. if goal=='coverage'else 1.-4.*r
        g=np.maximum(0.,cost[:,None,:]+base*t[:,:,None]).mean(2)
        if goal=='benefit':g=np.where(4.*t<=B,g,np.inf)
        row=[]
        for budget in BUDGETS:
            score=(g+budget)/t
            j,l=np.unravel_index(np.argmin(score),score.shape)
            row.append((BETA[j],DUAL[l],score[j,l]))
        result.append(row)
    return result

def candidate(z,p,shape,amplitude):
    """Evaluate every threshold under the same pilot observations."""
    t=np.ones_like(z)if shape=='endpoint'else amplitude*z
    benefit=2.*t-t*t
    harm=2.*t+t*t
    mask=(z[None,:]>=THRESHOLD[:,None]).astype(float)
    q=mask.mean(1)
    data=[]
    for k,a in enumerate((np.ones_like(z),harm,4.*t)):
        log=tilt(p[:,None],a[:,None]*ALPHA[None])
        if k==2:log-=benefit[:,None]*ALPHA[None]
        mean=mask@log/len(z)
        score=(mean[None]+np.asarray(BUDGETS)[:,None,None])/ALPHA[None,None,:]
        j=np.argmin(score,axis=2)
        val=np.take_along_axis(score,j[:,:,None],axis=2)[:,:,0]
        data.append((ALPHA[j],val))
    return q,data

def plan(i,pilot):
    m,K,c=DESIGN[i]
    z=abs(np.tanh(pilot));p=.5*(1.-z)
    calc={'endpoint':candidate(z,p,'endpoint',1.)}
    for d in DAMP:calc[d]=candidate(z,p,'damped',d)
    rows=[]
    for level in LEVELS:
        upper=hard_upper(p,level)
        for j,budget in enumerate(BUDGETS):
            for mode in MODES:
                options=('endpoint',)if mode=='endpoint'else((1.,)if mode=='posterior'else DAMP)
                best=None
                for damp in options:
                    q,stats=calc[damp]
                    valid=((q>=.10)&(stats[0][1][j]<=.9*level*q)&(stats[1][1][j]<=.9*level*q)
                            &(stats[2][1][j]<0.))
                    for k in np.where(valid)[0]:
                        benefit=-stats[2][1][j,k]
                        value=(benefit,q[k])if mode=='benefit'else(q[k],benefit)
                        if best is None or value>best[0]:
                            best=(value,THRESHOLD[k],1. if damp=='endpoint'else float(damp),
                                  [float(x[j,k])for x,v in stats],float(q[k]),float(benefit))
                if best is None:best=((-1.,-1.),2.,0.,[1.,1.,1.],0.,0.)
                _,threshold,damp,(ar,ad,au),rate,util=best
                (bc,tc,qmax),(bu,tu,umax)=[v[j]for v in upper]
                rows.append(dict(i=i,m=m,K=K,c=c,level=level,budget=budget,mode=mode,
                                 seed=3012520000+i*100,n=len(z),threshold=threshold,
                                 damp=damp,ar=ar,ad=ad,au=au,pilot_q=rate,pilot_utility=util,
                                 bc=bc,tc=tc,bu=bu,tu=tu,pilot_qmax=qmax,pilot_umax=umax))
    return rows

def evaluate(f,hard,budget,row):
    """Positive signed margins indicate the desired inequalities."""
    z=abs(np.tanh(f))
    p=.5*(1.-z)
    level=float(row['level']);r=level/3.
    use=z>=float(row['threshold'])
    q=use.mean()
    t=np.ones_like(z)if row['mode']=='endpoint'else z*float(row['damp'])
    b=t*(2.-t);w=t*(2.+t)
    ar,ad,au,bc,tc,bu,tu=[float(row[k])for k in ('ar','ad','au','bc','tc','bu','tu')]
    safe=q*level-(budget+np.mean(use*tilt(p,ar)))/ar
    damage=q*level-(budget+np.mean(use*tilt(p,ad*w)))/ad
    benefit=(np.mean(use*(au*b-tilt(p,4.*au*t)))-budget)/au
    qmax=(budget+np.maximum(0.,tc+bc*r+tilt(p,-bc)).mean())/tc
    umax=(budget+np.maximum(0.,tu*(1.-4.*r)+bu*r+tilt(p,-bu)).mean())/tu
    if float(row['threshold'])>1.:safe=damage=benefit=0.
    wrong=.5*(1.-hard*np.sign(f))
    return np.asarray([q,safe,damage,benefit,q-qmax,benefit-umax,qmax,umax,
               np.mean(use*wrong),np.mean(use*w*wrong),np.mean(use*(b-4.*t*wrong)),np.mean(use*t)])

def path(i):
    return ROOT/f'ends_geo_pf_action_{i}.npz'

def generate(i,pilot,replay):
    import ends_geo_pf_action_finite as finite
    plans=plan(i,pilot)
    values=np.array([[evaluate(f,hard,gap,row)for row in plans]for f,hard,gap,_ in replay])
    assert values.shape==(32,len(LEVELS)*len(BUDGETS)*len(MODES),len(KEYS))
    assert np.isfinite(values).all()
    for a,b in ((0,6),(3,7)):
        assert np.max(abs(values[:,:,a]-values[:,:,b]-values[:,:,4+int(a>0)]))<1.e-10
    save(f'ends_geo_pf_action_plan_{i}',plans)
    np.savez_compressed(path(i),values=values,keys=KEYS)
    finite.generate(i,pilot,replay,plans)

def report():
    results=[];best=[]
    total=len(DESIGN)*len(LEVELS)*len(BUDGETS)*len(MODES)*len(DELTAS)
    crit=student.ppf(1.-.05/total,31)
    for i,(m,K,c)in enumerate(DESIGN):
        rows=table(f'ends_geo_pf_action_plan_{i}')
        with np.load(path(i),allow_pickle=False)as p:
            assert tuple(p['keys'])==KEYS
            values=p['values']
        assert values.shape==(32,len(rows),len(KEYS))and np.isfinite(values).all()
        keys=[(l,b,name)for l in LEVELS for b in BUDGETS for name in MODES]
        assert len(keys)==len(rows)
        for j,q in enumerate(rows):
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']))==(i,m,K,c)
            assert int(q['seed'])==3012520000+i*100 and int(q['n'])==512
            assert (float(q['level']),float(q['budget']),q['mode'])==keys[j]
            assert 4.*float(q['tu'])<=float(q['bu'])
            p=values[:,j]
            out=dict(**q,multiplicity=total,critical=crit)
            for k,key in enumerate(KEYS):
                v=p[:,k];mu=v.mean();se=v.std(ddof=1)/np.sqrt(len(v))
                out[key]=mu
                out['se_'+key]=se
                if key in DELTAS:out['lo_'+key]=mu-crit*se
            passed=min(out['lo_'+key]for key in DELTAS[:4])>0.
            out['certified']=int(passed)
            out['q_dominates']=int(passed and out['lo_better_coverage']>0.)
            out['u_dominates']=int(passed and out['lo_better_benefit']>0.)
            out['hard_prob']=out['wrong']/out['coverage']if out['coverage']>0. else -1.
            out['hard_cost']=out['harm']/out['coverage']if out['coverage']>0. else -1.
            out['hard_severity']=out['harm']/out['wrong']if out['wrong']>0. else -1.
            results.append(out)
        for level in LEVELS:
            selected=[x for x in results if int(x['i'])==i and float(x['level'])==level]
            for mode in MODES:
                options=[x for x in selected if x['mode']==mode]
                field='lo_benefit'if mode=='benefit'else'lo_coverage'
                choice=max(options,key=lambda x:(x['certified'],x[field],x['lo_benefit']))
                best.append(choice)
        print('action',i,*[(x['mode'],float(x['level']),round(x['lo_coverage'],3),
                         round(x['lo_benefit'],3),x['q_dominates'],x['u_dominates'])
                    for x in best[-len(LEVELS)*len(MODES):]if x['certified']],flush=True)
    assert len(results)*len(DELTAS)==total
    save('ends_geo_pf_action_results',results)
    save('ends_geo_pf_action_best',best)
    import ends_geo_pf_action_finite as finite
    finite.report()

if __name__=='__main__':report()
