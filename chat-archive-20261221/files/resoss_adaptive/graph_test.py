"""Frozen, paired graph experiment. Uses separately checked Numba scores for the classical bit reference."""
from graph_plan import *
import paired_stats as ps
from scipy.stats import ttest_1samp, binomtest
PRIMARY=['first','raw','linear','ablate','uncalibrated','fixed_cal','vector','nri']
LEARNED=['neural','raw','linear','ablate','fixed']
def score_sensor(y,t,i,j,sensor):
    import node_fit as nf
    import graphnet
    y=observe(y,sensor)
    n,lam=SETTINGS[j]
    scores={};seconds={}
    a=y.reshape(-1,T,P)
    start=time.perf_counter()
    x=blocks(a,EPS0)
    H=precision(a,EPS0)
    seconds['construct']=time.perf_counter()-start
    for key in LEARNED:
        model=get(file(i,sensor,key))
        start=time.perf_counter()
        mu=factors_for(model,a,x,key)
        s,Q=build(x,n,H,mu)
        coef=float(model['cal_scale']);info=float(model['cal_info'])
        z=solve(s,Q,lam,coef,info)
        scores['fixed_cal' if key=='fixed' else key]=z
        seconds[key]=time.perf_counter()-start
        if key=='neural':
            scores['first']=lam*s*coef
            scores['uncalibrated']=solve(s,Q,lam)
            scores['prior']=edge_posterior(s*coef,Q*info,lam,method='prior')
        if key=='fixed':scores['fixed']=solve(s,Q,lam)
        del Q
    for key in ('vector','nri','mmse'):
        start=time.perf_counter()
        if key=='mmse':v=graphnet.reference(y,signed=sensor=='bit')
        else:v=graphnet.predict(y,get(file(i,sensor,key,j)))
        scores[key]=v
        seconds[key]=time.perf_counter()-start
    z=np.stack(list(scores.values())).astype('float32')
    assert z.shape==(len(scores),len(y),n*(n-1)//2) and np.isfinite(z).all()
    return dict(code=sign_hash(y),keys=list(scores),pred=z,labels=t.astype('uint8'),
                timekeys=list(seconds),seconds=list(seconds.values()))
def generate():
    for i in range(REPEATS):
        if not (WEIGHTS/f'ready_{i:02d}.npz').exists():continue
        for j,(n,lam) in enumerate(SETTINGS):
            if all(test_file(i,s,j).exists() for s in SENSORS):continue
            y,t=test_set(i,j)
            for sensor in SENSORS:
                f=test_file(i,sensor,j)
                if f.exists():continue
                start=time.perf_counter()
                save_to(f,score_sensor(y,t,i,j,sensor))
                print(i,j,sensor,round(time.perf_counter()-start,1),flush=True)
def read(i,j,sensor):
    a=get(test_file(i,sensor,j))
    t=a['labels']
    z=dict(zip(a['keys'].tolist(),a['pred']))
    if sensor=='bit':
        w=get(ref_file(i,j))
        assert w['code']==a['code'] and np.array_equal(w['labels'],t)
        z['probit']=w['logit']
    return t.astype(float),z
def summary():
    raw=[];means=[];deltas=[]
    for j,(n,lam) in enumerate(SETTINGS):
        for sensor in SENSORS:
            cells={}
            for i in range(REPEATS):
                t,z=read(i,j,sensor)
                for key,val in z.items():
                    a=report(key,t,val.astype(float))
                    raw.append(dict(setting=j,n=n,lam=lam,sensor=sensor,rep=i,**a))
                    cells.setdefault(key,[]).append([a['auc'],a['acc'],a['bce']])
            for key,items in cells.items():
                m,l,h=ci(np.array(items)[:,2])
                u=np.mean(items,axis=0)
                means.append(dict(setting=j,n=n,lam=lam,sensor=sensor,key=key,auc=u[0],acc=u[1],
                                  bce=m,low=l,high=h,reps=REPEATS,graphs=REPEATS*N_TEST))
            for key in PRIMARY+(['probit']if sensor=='bit'else []):
                d=(np.array(cells[key])-np.array(cells['neural']))[:,2]
                m,l,h=ci(d);wins=np.count_nonzero(d>0);nz=np.count_nonzero(d)
                p=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(m)<1.e-14)
                deltas.append(dict(setting=j,n=n,lam=lam,sensor=sensor,key='neural',other=key,delta=m,low=l,high=h,
                    p=p,wins=wins,nz=nz,sign=binomtest(wins,nz,.5).pvalue if nz else 1.,primary=1,holm='',holm_sign=''))
            print(n,lam,sensor,[(k,round(float(np.mean(v,0)[2]),5))for k,v in cells.items()],flush=True)
    assert ps.adjust(deltas)==68
    sign=[dict(primary=1,p=r['sign'])for r in deltas]
    assert ps.adjust(sign)==68
    for r,q in zip(deltas,sign):r['holm_sign']=q['holm']
    save('graph_test_raw',raw);save('graph_test_means',means);save('graph_test_compare',deltas)
def run():
    generate()
    done=sum(test_file(i,s,j).exists() for i in range(REPEATS) for j in range(len(SETTINGS)) for s in SENSORS)
    ref=sum(ref_file(i,j).exists() for i in range(REPEATS) for j in range(len(SETTINGS)))
    print('finished',done,ref,flush=True)
    if done==REPEATS*len(SETTINGS)*len(SENSORS) and ref==REPEATS*len(SETTINGS):summary()
if __name__=='__main__':run()
