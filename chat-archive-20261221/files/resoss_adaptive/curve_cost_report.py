"""Aggregate comparisons and replay the two forward decisions, including probes."""
from curve_cost import *
MAIN2=('slow','spectrum')
OTHERS=[k for k in NAMES+RULES if k not in MAIN2]+['uniform4','uniform8','uniform12','uniform16','spline',
              'v_old','slow_nn_old','v_new','slow_nn_new']
ALL2=list(MAIN2)+OTHERS
def inspect_err(b,k,models,prev):
    i=np.arange(BATCH)
    if k in ('uniform4','uniform8','uniform16','spline'):
        return b['alt'][:,('uniform4','uniform8','uniform16','spline').index(k)],np.ones(BATCH,int)
    if k=='uniform12':return b['error'][:,1],np.ones(BATCH,int)
    if k.endswith(('_old','_new')):
        g=k[:-4]
        j=assign(rank_values(b,g,prev[g]),prev[g]['counts'])
        return b['old' if k.endswith('_old')else 'error'][i,j],j
    j=choose(b,k,models[k])
    return b['error'][i,j],j
def report():
    models=price_models();prev=policies()
    runs=[];results={};mean=[];comp=[];extra=[];groups=[];oracle=[]
    for k in EXAM:
        z=[]
        for r in range(20):
            a=bundle(k,r);q={};sat=a['sat']>4.
            for name in ALL2:
                g,j=inspect_err(a,name,models,prev)
                assert np.isfinite(g).all() and LEVELS[j].sum()==BATCH*21
                q[name]=g
                x=abs(g)
                runs.append(dict(group=k,r=r,name=name,mae=x.mean(),bias=g.mean(),sq=np.mean(g*g),max=x.max(),
                       high=(x>.01).mean(),bad=(x>.1).mean(),sat=sat.mean(),
                       sat_err=x[sat].sum()/BATCH,other_err=x[~sat].sum()/BATCH,
                       **{'M'+str(n):v for n,v in zip(LEVELS,np.bincount(j,minlength=5))}))
            z.append(np.column_stack([q[n] for n in ALL2]))
            # Uses held-out endpoints and is not a valid solver. Records only
            # the hindsight minimum for the same set of discrete approximants.
            j,v=optimal(abs(a['error']),UNIT,BATCH)
            assert v<=min(abs(q[name]).sum()for name in NAMES+RULES)+1.e-9
            oracle.append(dict(group=k,r=r,hindsight=v/BATCH))
        results[k]=np.stack(z)
    save('curve_price_runs',runs);save('curve_price_hindsight',oracle)
    for name,keys in [('new','QRST'),('boundary','UV')]+[(k,[k])for k in EXAM]:
        q=np.concatenate([results[k]for k in keys],axis=1)
        for i,k in enumerate(ALL2):
            x=q[:,:,i];a=abs(x)
            v=[r for r in runs if r['group']in keys and r['name']==k]
            mean.append(dict(group=name,name=k,mae=a.mean(),bias=x.mean(),rmse=np.mean(a*a)**.5,
                        median=np.median(a),p95=np.quantile(a,.95),p99=np.quantile(a,.99),p999=np.quantile(a,.999),
                        max=a.max(),above=(a>.01).mean(),bad=(a>.1).mean(),
                        **{f:np.mean([s[f]for s in v])for f in ['sat','sat_err','other_err']+['M'+str(n)for n in LEVELS]}))
        for k,u in [(k,u)for k in MAIN2 for u in OTHERS]+[MAIN2]:
            i,j=ALL2.index(k),ALL2.index(u)
            A=abs(q[:,:,i]).mean(1);B=abs(q[:,:,j]).mean(1)
            row=dict(group=name,first=k,second=u,**contrast(B-A),ratio=A.mean()/B.mean(),
                     bias=(q[:,:,i]-q[:,:,j]).mean())
            (comp if name=='new'else extra if name=='boundary'else groups).append(row)
    assert len(comp)==31 and len(groups)==186
    for key,d in [('primary',comp),('groups',groups)]:
        adjust(d)
        for u in d:u['both']=u['result']if u['result']==u['result_sign']else 0
        save('curve_price_'+key,d)
        print(key,[sum(q['both']==j for q in d)for j in (1,-1,0)])
    save('curve_price_means',mean);save('curve_price_boundary',extra)
    for v in mean:
        if v['group']=='new'or v['name']in MAIN2:
            print(v['group'],v['name'],*[round(float(v[a]),7)for a in ('mae','bias','p99','max','above','sat_err')])
    for name in MAIN2:
        print(name,{q['second']:q['both']for q in comp if q['first']==name})
def resolve(z,t,d,name,models):
    """Predictor can be prepared and cached before any endpoint is available."""
    if z.shape!=(BATCH,2)or t.shape!=z.shape or not d.nu:raise ValueError('512 known conditions, positive clock')
    x=slow_features(z,t,d)[2];w=physics_prior(x)
    a=dict(X=x,C=None);calls=0;out=[]
    p=categories(d)[0][80:241]
    probe=name in ('spectrum','combined','peak','rough','probe')
    if probe:
        initial=encode_many(z,t,d,p[::16])
        calls+=11*BATCH
        a['C']=difficult(initial,p[::16],d)
    if name in ('uniform4','uniform12'):
        j=np.ones(BATCH,int)
    else:j=choose(a,name,models[name])
    for l,n in enumerate(LEVELS):
        ids=np.flatnonzero(j==l)
        if len(ids)==0:continue
        stride=160//(n-1)
        u=p[::stride]
        if probe:
            f=np.empty((len(ids),n,ND))
            has=np.arange(n)%((n-1)//10)==0
            f[:,has]=initial[ids]
            if (~has).any():
                f[:,~has]=encode_many(z[ids],t[ids],d,u[~has])
                calls+=len(ids)*(n-11)
        else:
            f=encode_many(z[ids],t[ids],d,u)
            calls+=len(ids)*n
        out.append((ids,f))
    assert calls==BATCH*21 and sum(len(x[0])for x in out)==BATCH
    return dict(w=w,calls=calls,blocks=out,choice=j,kind='cubic'if name=='uniform4'else '12')
def predict_resolved(q,d,y):
    if y.shape!=(BATCH,4):raise ValueError('512 endpoints')
    v=np.empty((len(y),8))
    for i,f in q['blocks']:
        v[i]=high(f,d,y[i],q['kind'])
    return guarded(physics_log(v,q['w'])[:,None],y)[:,0]

def compare_served(blocks):
    models=price_models();prev=policies();t0=time.perf_counter()
    s=4094000001
    rng=np.random.default_rng(s)
    z,t=conditions(BATCH,s)
    d=DESIGN['Q']
    a=resolve(z,t,d,'spectrum',models)
    predict_resolved(a,d,stack(z));optimal(np.zeros((BATCH,5)),UNIT,BATCH)
    paths=[]
    for r in range(blocks):
        for k in EXAM:
            d=DESIGN[k];s=source(k,r)
            z,t=conditions(FRESH,s+15000)
            x=bundle(k,r)
            y=load(samplepath(k,r))['Y'][BATCH:]
            jobs=['slow','spectrum','uniform12','peak','raw']
            if r==0:jobs+=['combined','probe','visible','rough','uniform4']
            for name in rng.permutation(jobs):
                gc.collect()
                start=time.perf_counter()
                q=resolve(z[BATCH:],t[BATCH:],d,name,models)
                mid=time.perf_counter()
                v=predict_resolved(q,d,y)
                end=time.perf_counter()
                g,j=inspect_err(x,name,models,prev)
                diff=abs(v-x['ref']-g).max()
                assert diff<1.e-7 and np.array_equal(j,q['choice']),(diff,name,k,r)
                paths.append(dict(group=k,r=r,name=name,construction=mid-start,integration=end-mid,
                   elapsed=end-start,ms=1000.*(end-start)/BATCH,solves=q['calls'],error=diff))
            print(k,r,round(time.perf_counter()-t0,1),flush=True)
    save('curve_price_service',paths)
if __name__=='__main__':
    if len(sys.argv)>1:compare_served(int(sys.argv[1]))
    else:report()
