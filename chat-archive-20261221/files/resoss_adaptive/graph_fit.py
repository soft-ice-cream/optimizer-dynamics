"""All mechanisms and seeds are fixed in graph_protocol.md."""
from graph_plan import *
import node_fit as nf
import graphnet
def fit_empty(i):
    seed=1260000000+i*100000
    start=time.perf_counter()
    bank=singletons(4096,seed,EPS0,smoothed=True)
    cal=singletons(2048,seed+3000,EPS0,smoothed=True)
    sim=time.perf_counter()-start
    for sensor in SENSORS:
        y=observe(bank['y'],sensor)
        c=observe(cal['y'],sensor)
        x=blocks(y);cx=blocks(c)
        H=precision(c,EPS0)
        for key in ('fixed','linear',*TRAINED):
            f=file(i,sensor,key)
            if f.exists():continue
            t=time.perf_counter()
            if key=='fixed':model={}
            elif key=='linear':model=dict(coef=linear_fit(y,bank,True,ridge=.04))
            else:
                model=nf.fit(bank,x,seed+5000,kind='raw' if key=='ablate' else 'full',
                      cond=key!='raw',loss='mse',skip=key!='ablate',steps=800)
            fit_seconds=time.perf_counter()-t
            t=time.perf_counter()
            mu=factors_for(model,c,cx,key)
            z=moments(mu,H,(cal['sm'],cal['su']),allow=False)
            if z['inner']<=0.:z.update(scale=0.,info=0.)
            model.update({f'cal_{k}':v for k,v in z.items()})
            model.update(seed=seed,fit_seconds=fit_seconds,sim_seconds=sim,cal_seconds=time.perf_counter()-t)
            save_to(f,model)
            aa=factors_for(get(f),c,cx,key)
            assert max(abs(a-b).max()for a,b in zip(aa,mu))<1.e-9
        print('isolated',i,sensor,round(time.perf_counter()-start,2),flush=True)
def fit_supervised(i,setting):
    n,lam=SETTINGS[setting]
    seed=1270000000+100000*i+10000*setting
    t=time.perf_counter()
    y,labels=simulate(6144//n,n,seed,EPS0,lam)
    sim=time.perf_counter()-t
    for sensor in SENSORS:
        a=observe(y,sensor)
        for kind,kw in [('vector',graphnet.VECTOR),('nri',graphnet.NRI)]:
            f=file(i,sensor,kind,setting)
            if f.exists():continue
            start=time.perf_counter()
            m=graphnet.fit(a,labels,seed+5000,**kw)
            m.update(fit_seconds=time.perf_counter()-start,sim_seconds=sim,cal_seconds=0.)
            save_to(f,m)
            z=graphnet.predict(a[:24],m)
            assert np.array_equal(graphnet.predict(a[:24],get(f)),z) and np.isfinite(z).all()
    print('graph',i,setting,round(time.perf_counter()-t,1),flush=True)
def all_files(i):
    for sensor in SENSORS:
        for key in ('fixed','linear',*TRAINED):
            yield sensor,key,-1,file(i,sensor,key)
        for j in range(len(SETTINGS)):
            for key in ('vector','nri'):
                yield sensor,key,j,file(i,sensor,key,j)
def summary():
    rows=[]
    for i in range(REPEATS):
        for sensor,key,j,f in all_files(i):
            m=get(f)
            if key=='linear':size=m['coef'].size
            elif key in ('vector','nri'):size=int(m['num_parameters'])
            else:size=sum(z.size for k,z in m.items() if k[0] in ('w','b') and k[1:].isdigit())
            rows.append(dict(rep=i,sensor=sensor,key=key,setting=j,params=size,
                    **{k:float(m.get(k,0.))for k in ('seed','fit_seconds','cal_seconds','sim_seconds',
                                  'cal_scale','cal_info','cal_var','cal_inner','cal_q')}))
    save('graph_training',rows)
def run():
    nf.torch.set_num_threads(1)
    for i in range(REPEATS):
        if all(f.exists() for _,_,_,f in all_files(i)):continue
        fit_empty(i)
        for j in range(len(SETTINGS)):fit_supervised(i,j)
        save_to(WEIGHTS/f'ready_{i:02d}.npz',dict(complete=1))
    summary()
if __name__=='__main__':run()
