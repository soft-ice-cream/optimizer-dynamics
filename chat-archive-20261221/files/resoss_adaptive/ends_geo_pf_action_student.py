"""Fresh finite-sample validation of selective endpoint estimation.

Seven fixed rules, a finite threshold/controller family and an upper
envelope for all full-amplitude policies. The learned rules are the first
registered fits, never the best replicate on a previous test fold.
"""
from common import np,ROOT,sys,time,table,save
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_geo_dev import DESIGN
from ends_geo_bound import reward
import ends_geo_pf_neural as neural
import ends_geo_pf_neural_cost as cost
import ends_geo_slots_dev as baseline
import ends_geo_pf_action_finite as finite

CASES=(0,1,2,3,7,16)
STUDENTS=('hard','causal','pair','smooth')
MODELS=('skip','cheap','local',*STUDENTS)
THRESHOLDS=(.35,.45,.55,.65,.70,.75,.80,.85,.90,.95,.98)
DAMP=(.40,.55,.70,.85,1.)
ACTS=('endpoint',*DAMP)
LEVELS=(.10,.20)
MULT=(0.,1.,2.,4.,6.,8.,12.,16.,24.,32.,48.,64.,96.,128.)
BATCH=256
REPS=64
TOTAL=len(CASES)*(len(MODELS)*len(THRESHOLDS)*len(ACTS)*8+len(LEVELS)*len(MULT)*2)
DELTA=.05/TOTAL

def fit(i):
    m,K,c=DESIGN[i]
    seed=3048000000+100000*i
    old=table(f'ends_geo_pf_neural_{i}')[0]
    assert int(old['seed'])==seed and int(old['u'])==0
    weights={}
    for key in STUDENTS:
        if key=='smooth':
            with np.load(ROOT/f'ends_geo_pf_student_{i}.npz',allow_pickle=False)as z:
                model={k:x.item()if x.ndim==0 else x for k,x in z.items()}
        else:
            x,M,T,p=cost.isolated(i,key,2048,seed,same=True)
            model=neural.en.neural(x,M,T,np.sqrt(K)*(c/K),seed+4,paired=p,**neural.CFG)
        assert int(model['seed'])==seed+4
        weights[key]=model
    return weights

def scores(i,y,weights):
    m,K,c=DESIGN[i];tau=c/K
    x=neural.extract(y,m,tau)
    out={key:neural.en.predict(x,weights[key])for key in STUDENTS}
    out['skip']=x['mixed']*(AMP*np.sqrt(K)*tau)
    for key in ('cheap','local'):out[key]=baseline.baseline(key,dict(y=y,m=m,tau=tau))
    return np.column_stack([out[k]for k in MODELS])

def verify(i,weights):
    m,K,c=DESIGN[i];tau=c/K
    old=table(f'ends_geo_pf_neural_{i}')[0]
    other=table(f'ends_geo_slots_bridge_{i}')[0]
    seed=int(old['seed'])+20
    n=int(old['ntest'])
    s=np.where(np.random.default_rng(seed+1).random(n)<.5,1.,-1.)
    y=simulate(draws(n,K,m,seed),m,AMP*s,tau)[0]
    pred=scores(i,y,weights)
    error=0.
    for j,k in enumerate(MODELS):
        ref=other if k=='cheap'else old
        h='integral_local'if k=='local'else k
        diff=reward(pred[:,j],s).mean()-float(ref['hardgain_'+h])
        error=max(abs(diff),error)
    if error>=1.e-7:raise ArithmeticError((i,error))
    return error

def batch(i,j,weights):
    m,K,c=DESIGN[i];tau=c/K
    seed=3013000000+i*10000+j*10
    d=draws(BATCH,K,m,seed)
    count,pool,chunk=(9,12,16)if c==8.64 else(1,1,64)
    v=neural.sm.bank(d,m,tau,seed+1,count=count,pool=pool,sweeps=2,local=True,chunk=chunk)
    p=scores(i,v['y'],weights)
    hard=v['anchor_sign'];r=v['label']
    assert np.all(v['M']==1.)and np.isfinite(p).all()and np.max(abs(r))<1.+1.e-10
    chk=np.where(np.random.default_rng(seed+1).random(BATCH)<.5,1.,-1.)
    assert np.array_equal(chk,hard)
    row=dict(i=i,m=m,K=K,c=c,j=j,n=BATCH,seed=seed,count=count,positive=(hard>0).sum(),
             softmean=r.mean(),diag=np.mean((r-hard)*r))
    for j,k in enumerate(MODELS):
        row['hard_'+k]=reward(p[:,j],hard).mean()
        row['soft_'+k]=reward(p[:,j],r).mean()
    return row,p,hard,np.clip(r,-1.,1.)

def ceilings(i,r):
    m,K,c=DESIGN[i]
    p=.5*(1.-abs(r))
    rows=[]
    for level in LEVELS:
        rate=level/3.
        for mult in MULT:
            a=1.+mult*rate
            for goal,k in (('q',0.),('u',4.)):
                vals=np.maximum(0.,a-(mult+k)*p)
                rows.append(dict(i=i,m=m,K=K,c=c,n=len(p),level=level,name=goal,mult=mult,
                                 limit=a,mean=vals.mean()))
    return rows

def measurements(i,x,y):
    m,K,c=DESIGN[i]
    rows=[]
    for j,key in enumerate(MODELS):
        for threshold in THRESHOLDS:
            for act in ACTS:
                plan=dict(mode='endpoint'if act=='endpoint'else 'damped',
                          damp=1. if act=='endpoint'else act,threshold=threshold)
                v=finite.observations(x[:,j],y,plan)
                rows.append(dict(i=i,m=m,K=K,c=c,key=key,**plan,**v))
    return rows

def run(*indices):
    for i in indices or CASES:
        if i not in CASES:raise ValueError('Unregistered design.')
        tic=time.perf_counter()
        weights=fit(i)
        err=verify(i,weights)
        print('recovered',i,err,round(time.perf_counter()-tic,1),flush=True)
        batches=[]
        for j in range(REPS):
            row,*vals=batch(i,j,weights)
            row['replay_error']=err
            batches.append((row,*vals))
            if (j+1)%16==0:print('selective',i,j+1,round(time.perf_counter()-tic,1),flush=True)
        p,h,r=[np.concatenate(v)for v in tuple(zip(*batches))[1:]]
        d=measurements(i,p,h)
        save(f'ends_geo_pf_action_student_source_{i}',[v[0]for v in batches])
        save(f'ends_geo_pf_action_student_count_{i}',d)
        save(f'ends_geo_pf_action_student_cap_{i}',ceilings(i,r))
        print('done',i,round(time.perf_counter()-tic,1),flush=True)
    if not indices:report()

def bounds(q):
    n=int(q['n']);s=int(q['accepted']);k=int(q['mistakes']);t=float(q['tmax'])
    harm=float(q['harm']);improvement=float(q['improvement'])
    w=t*(2.+t)
    qlo=finite.cp_lo(s,n,DELTA);qhi=finite.cp_hi(s,n,DELTA)
    rlo=finite.cp_lo(k,s,DELTA);rhi=finite.cp_hi(k,s,DELTA)
    dlo=w*finite.lower(harm/(w*s),s,DELTA)if s else 0.
    dhi=w*finite.upper(harm/(w*s),s,DELTA)if s else w
    if q['mode']=='endpoint':
        dlo=max(dlo,w*rlo)
    dhi=min(dhi,w*rhi)
    avg=(improvement/n+w)/(4.*t)
    ulo=4.*t*finite.lower(avg,n,DELTA)-w
    uhi=4.*t*finite.upper(avg,n,DELTA)-w
    error=k/s if s else -1.
    return dict(q=s/n,prob=error,damage=harm/s if s else -1.,benefit=improvement/n,
              effective=(s-k)/n,el=qlo*(1.-rhi),eh=qhi*(1.-rlo),
              severity=harm/k if k else -1.,sl=dlo/rhi if rhi>0. else 0.,
              sh=min(w,dhi/rlo)if rlo>0. else w,
              ql=qlo,qh=qhi,rl=rlo,rh=rhi,dl=dlo,dh=dhi,
              ul=ulo,uh=uhi,delta=DELTA,total=TOTAL)

def report():
    caps=[];rows=[];top=[];seeds=set()
    for i in CASES:
        m,K,c=DESIGN[i]
        d=table(f'ends_geo_pf_action_student_source_{i}')
        assert len(d)==REPS
        for j,q in enumerate(d):
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']),int(q['j']))==(i,m,K,c,j)
            seed=3013000000+i*10000+j*10
            assert int(q['n'])==BATCH and int(q['seed'])==seed and float(q['replay_error'])<1.e-7
            assert int(q['count'])==(9 if c==8.64 else 1)
            for off in (0,1):
                assert seed+off not in seeds
                seeds.add(seed+off)
        data=table(f'ends_geo_pf_action_student_count_{i}')
        ceiling=table(f'ends_geo_pf_action_student_cap_{i}')
        assert len(data)==len(MODELS)*len(THRESHOLDS)*len(ACTS)
        required={(k,z,'endpoint'if a=='endpoint'else 'damped',1. if a=='endpoint'else a)
                  for k in MODELS for z in THRESHOLDS for a in ACTS}
        assert {(x['key'],float(x['threshold']),x['mode'],float(x['damp']))for x in data}==required
        assert len(ceiling)==2*len(LEVELS)*len(MULT)
        for x in data:
            assert int(x['n'])==BATCH*REPS and int(x['i'])==i
            rows.append(dict(**x,**bounds(x)))
        for x in ceiling:
            assert int(x['n'])==BATCH*REPS and int(x['i'])==i
            scale=float(x['limit'])
            high=scale*finite.upper(float(x['mean'])/scale,BATCH*REPS,DELTA)
            caps.append(dict(**x,high=min(1.,high)))
        for level in LEVELS:
            get=lambda k:min(x['high']for x in caps if int(x['i'])==i
                             and float(x['level'])==level and x['name']==k)
            cq,cu=get('q'),get('u')
            report=[]
            for key in MODELS:
                pool=[x for x in rows if int(x['i'])==i and x['key']==key]
                good=[x for x in pool if x['ql']>0. and x['rh']<=level and x['dh']<=level and x['ul']>0.]
                possible=[x for x in pool if x['rl']<=level and x['dl']<=level and x['uh']>0.]
                for goal in ('q','e','u'):
                    field=goal+'l'
                    best=max(good,key=lambda x:(x[field],x['ul'],x['ql']))if good else None
                    item=dict(i=i,m=m,K=K,c=c,level=level,key=key,goal=goal,
                              passed=len(good),possible=len(possible),q_cap=cq,u_cap=cu,
                              q_possible=max([0.]+[x['qh']for x in possible]),
                              e_possible=max([0.]+[x['eh']for x in possible]),
                              u_possible=max([0.]+[x['uh']for x in possible]))
                    fields=('mode','damp','threshold','q','prob','damage','severity','benefit',
                            'effective','el','eh','sl','sh',
                            'ql','qh','rl','rh','dl','dh','ul','uh')
                    for name in fields:item[name]=best[name]if best is not None else ('none'if name=='mode'else 0.)
                    item['q_above_full']=int(item['ql']>cq)
                    item['e_above_full']=int(item['el']>cq)
                    item['u_above_full']=int(item['ul']>cu)
                    item['both_above_full']=int(any(x['ql']>cq and x['ul']>cu for x in good))
                    report.append(item)
            for item in report:
                goal=item['goal']
                for other in MODELS:
                    rival=next(x for x in report if x['goal']==goal and x['key']==other)
                    item['above_'+other]=int(item[goal+'l']>rival[goal+'_possible'])
                if item['key']=='smooth'and item['goal']=='q':
                    print('selective',i,level,*[round(item[k],4)for k in ('ql','rh','dh','ul','q_cap','u_cap')])
                top.append(item)
    assert len(rows)*8+len(caps)==TOTAL
    save('ends_geo_pf_action_student_caps',caps)
    save('ends_geo_pf_action_student_estimates',rows)
    save('ends_geo_pf_action_student_best',top)

if __name__=='__main__':
    if sys.argv[1]=='run':
        neural.configure()
        run(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='report':report()
    else:raise ValueError('Use run or report.')
