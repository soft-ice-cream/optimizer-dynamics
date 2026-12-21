"""Post hoc wall clock and error trade-offs on the same second-half batches."""
from curve_cost_report import *
OPTIONS=('slow','peak','raw','exact','n21','n41','n81','n161')
def uniform(z,t,d,count):
    x=slow_features(z,t,d)[2]
    p=categories(d)[0]
    if count!=321:p=p[80:241:160//(count-1)]
    assert len(p)==count
    f=encode_many(z,t,d,p)
    return physics_prior(x),f,p
def evaluate_full(prepared,d,Y,count):
    w,f,p=prepared
    v=integrate(f,p,d,Y,'exact')if count==321 else high(f,d,Y)
    return guarded(physics_log(v,w)[:,None],Y)[:,0]
def timed(n):
    t0=time.perf_counter()
    models=price_models()
    steps=[];g=np.random.default_rng(4110000000)
    z,t=conditions(BATCH,4110100000)
    d=DESIGN['Q']
    for name in ('peak','slow','raw'):predict_resolved(resolve(z,t,d,name,models),d,stack(z))
    for count in (21,41,81,161):evaluate_full(uniform(z[:3],t[:3],d,count),d,stack(z[:3]),count)
    for r in range(n):
        for k in 'QRST':
            d=DESIGN[k];a=bundle(k,r)
            z,t=conditions(FRESH,source(k,r)+15000)
            z,t=z[BATCH:],t[BATCH:]
            y=load(samplepath(k,r))['Y'][BATCH:]
            for name in g.permutation(OPTIONS):
                gc.collect()
                if name in ('slow','peak','raw'):
                    start=time.perf_counter()
                    h=resolve(z,t,d,name,models)
                    middle=time.perf_counter()
                    v=predict_resolved(h,d,y)
                    stop=time.perf_counter()
                    expected=a['ref']+a['error'][np.arange(len(y)),h['choice']]
                    count=h['calls']//BATCH
                else:
                    count=321 if name=='exact'else int(name[1:])
                    start=time.perf_counter()
                    h=uniform(z,t,d,count)
                    middle=time.perf_counter()
                    v=evaluate_full(h,d,y,count)
                    stop=time.perf_counter()
                    expected=a['ref'] if count==321 else a['ref']+a['error'][:,list(LEVELS).index(count)]
                err=abs(v-expected).max()
                assert err<1.e-7
                steps.append(dict(group=k,r=r,name=name,solves=count,batch=BATCH,construction=middle-start,
                      evaluation=stop-middle,ms=(stop-start)*1000./BATCH,err=err))
                del h
            print(k,r,round(time.perf_counter()-t0,1),flush=True)
    save('curve_pair_timing',steps)
def report():
    models=price_models()
    a=table('curve_pair_timing')
    m=[u for u in a if u['name']=='slow']
    assert len(m)==12 and len(a)==96
    run=[];table0=[];tests=[]
    for k in 'QRST':
        for r in range(20):
            x=bundle(k,r)
            for name in OPTIONS:
                if name in models:
                    h=x['error'][np.arange(BATCH),choose(x,name,models[name])]
                elif name=='exact':h=np.zeros(BATCH)
                else:h=x['error'][:,list(LEVELS).index(int(name[1:]))]
                run.append(dict(group=k,r=r,name=name,mae=abs(h).mean(),above=(abs(h)>.01).mean(),
                                max=abs(h).max(),bias=h.mean(),above1=(abs(h)>.001).mean()))
    def med(name):return np.array([float(u['ms'])for u in a if u['name']==name])
    def vals(name):return np.array([u['mae']for u in run if u['name']==name]).reshape(4,20).mean(0)
    for name in OPTIONS:
        p=[v for v in run if v['name']==name]
        v=med(name);g=v/med('slow')
        u=dict(name=name,ms=v.mean(),median=np.median(v),relative=v.mean()/med('slow').mean(),
           speed_median=np.median(g),speed_min=g.min(),speed_max=g.max(),
           mae=vals(name).mean(),max=max(b['max']for b in p),above=np.mean([b['above']for b in p]),
           above1=np.mean([b['above1']for b in p]),bias=np.mean([b['bias']for b in p]))
        print(name,*[round(u[f],7)for f in ('ms','relative','mae','above','max')])
        table0.append(u)
        if name not in ('slow','exact'):
            tests.append(dict(first='slow',second=name,**contrast(vals(name)-vals('slow'))))
    adjust(tests)
    for h in tests:h['both']=h['result']if h['result']==h['result_sign']else 0
    save('curve_pair_runs',run);save('curve_pair_means',table0);save('curve_pair_tests',tests)
if __name__=='__main__':
    if len(sys.argv)>1:timed(int(sys.argv[1]))
    report()
