"""Deployment using the new node choices and a single fitted allocator.
Only states, gains and the known design enter build(). The scored outcome
is supplied later, so the per-input probabilities still define a density.
"""
from knots_report import *
from dataclasses import dataclass

@dataclass
class Plan:
    design:Spec
    policy:str
    kind:str
    levels:np.ndarray
    mixture:np.ndarray
    blocks:list
    solves:int

def supports_selection(policy,kind):
    return ((policy,kind)in B_SETTINGS or
            (kind in ('hybrid','tilt') and policy in ('field','real','first','raw','tree')) or
            (kind=='tilt' and policy=='n21'))

def build(z,t,d,models,policy='field',kind='risk',init=0):
    if not supports_selection(policy,kind):
        raise ValueError('Unsupported policy and knot selection')
    if z.shape!=(BATCH,2)or t.shape!=z.shape or d.nu<=0.:raise ValueError('512 visible inputs and positive clock required')
    if not 0<=init<n_init(policy):raise ValueError('Invalid initialization')
    if not np.isfinite(z).all() or not np.isfinite(t).all():raise ValueError('Nonfinite inputs')
    p=categories(d)[0];cost=0
    X=slow_features(z,t,d)[2]
    pi0=physics_prior(X)
    probe=policy in BPROBES
    C=None
    if probe:
        base=np.arange(80,241,16)
        fp=encode_many(z,t,d,p[base])
        C=difficult(fp,p[base],d)
        cost+=11*BATCH
    j=b_sched(X,C,policy,models,init)
    levels=LEVELS[j];blocks=[]
    for n in LEVELS:
        take=np.flatnonzero(levels==n)
        if not len(take):continue
        choice=('risk' if n==11 else 'uniform')if kind=='hybrid'else kind
        nodes=node_ids(d,int(n),choice)
        if not probe:
            f=encode_many(z[take],t[take],d,p[nodes])
            cost+=n*len(take)
        else:
            seen=np.isin(nodes,base)
            if not np.array_equal(nodes[seen],base):raise ValueError('Cannot reuse probes')
            f=np.empty((len(take),n,38))
            f[:,seen]=fp[take]
            if not seen.all():
                f[:,~seen]=encode_many(z[take],t[take],d,p[nodes[~seen]])
                cost+=(n-11)*len(take)
        blocks.append((take,f))
    expect=BATCH*(int(policy[1:]) if policy in FIX else 21)
    if cost!=expect or levels.sum()!=cost:raise ArithmeticError('Budget mismatch')
    return Plan(d,policy,kind,levels,pi0,blocks,int(cost))

def apply_table(plan,y,par):
    if y.shape!=(BATCH,4)or not np.isfinite(y).all():raise ValueError('Expected 512 finite observations in R4')
    pred=np.empty((BATCH,8))
    for idx,f in plan.blocks:
        choice=('risk' if f.shape[1]==11 else 'uniform')if plan.kind=='hybrid'else plan.kind
        pred[idx]=value(f,plan.design,y[idx],choice,par)
    ll=guarded(physics_log(pred,plan.mixture)[:,None],y)[:,0]
    if not np.isfinite(ll).all():raise ArithmeticError('Nonfinite output')
    return ll

def replay(timing=False):
    models=load_b_models();par=parameters()
    rows=[]
    if timing:
        methods=[('n11','risk'),('n11','local'),('field','risk'),('field','kernel'),('rough','kernel'),
                 ('n21','local'),('tree','risk'),('probe','extra'),('n81','local'),('exact','local')]
        # Warm-up specializations outside of the recorded runs.
        d=B_DESIGN['B3'];z,t=conditions(BATCH,4289000001);y=stack(z)
        for name,kind in methods:
            if name=='exact':
                evaluate_full_warmup(z[:3],t[:3],d,y[:3])
            else:apply_table(build(z,t,d,models,name,kind),y,par)
        keys=B_KEYS[:4]
    else:
        methods=[('field','risk'),('first','risk'),('rough','extra'),('probe','extra'),('peak','kernel'),
                  ('raw','kernel'),('tree','kernel'),('real','risk'),('n11','qdeim'),('n11','risk'),('n21','risk')]
        keys=B_KEYS
    for k in keys:
        d=B_DESIGN[k]
        for r in range(2 if timing else 1):
            a=load(B_file(k,r));i=r%2 if timing else B_KEYS.index(k)%2
            z=unstack(a['X'][:,i,12:16]);t=a['X'][:,i,16:18];y=a['Y']
            rng=np.random.default_rng(4289100000+B_KEYS.index(k)*100+r)
            for v in rng.permutation(len(methods)):
                s,h=methods[v]
                initial=0 if timing or n_init(s)==1 else B_KEYS.index(k)
                gc.collect()
                t0=time.perf_counter()
                if s=='exact':
                    plan=prepare_table(z,t,d,'exact',models)
                    t1=time.perf_counter();b=log_density(plan,y,'local',par);t2=time.perf_counter()
                    expected=a['ref'][:,i]
                else:
                    plan=build(z,t,d,models,s,h,initial)
                    t1=time.perf_counter();b=apply_table(plan,y,par);t2=time.perf_counter()
                    g=b_sched(a['X'][:,i],a['C'][:,i],s,models,initial)
                    if not np.array_equal(LEVELS[g],plan.levels):raise ArithmeticError('Different schedule')
                    expected=a['ref'][:,i]+a['err'][np.arange(BATCH),i,OPTIONS.index(h),g]
                err=abs(b-expected).max()
                if err>1.e-7:raise ArithmeticError((k,r,s,h,err))
                rows.append(dict(group=k,r=r,pos=i,policy=s,kind=h,init=initial,solves=plan.solves,
                    construct=t1-t0,apply=t2-t1,ms=1000.*(t2-t0)/BATCH,error=err))
                del plan
            print(k,r,len(rows),flush=True)
    save('knots_timing' if timing else 'knots_replay',rows)
    print('max',max(q['error']for q in rows))
    if timing:
        a=[]
        for name,kind in methods:
            x=np.array([q['ms']for q in rows if q['policy']==name and q['kind']==kind])
            assert len(x)==8
            a.append(dict(name=name+'_'+kind,ms=x.mean(),median=np.median(x),low=x.min(),high=x.max()))
            print(name,kind,round(x.mean(),5))
        save('knots_time_summary',a)

def evaluate_full_warmup(z,t,d,y):
    a=query(z,t,d,y,321,mode='exact')
    return guarded(physics_log(a,physics_prior(slow_features(z,t,d)[2]))[:,None],y)
if __name__=='__main__':replay('timing'in sys.argv[1:])
