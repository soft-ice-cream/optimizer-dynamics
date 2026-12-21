"""Independent paired tests under the second, stronger family of controls."""
from efficiency_fit import *
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
MAIN='local'
REF=['hard','hard4','hard8','rb4','pathOwn','heatOwn','prior','teacher','all1','all','fm8','fcflow','analytic']
SPECS=dict(local=residual(),hard=residual('hard'),hard4=residual('hard',4096),hard8=residual('hard',8192,280),
          rb4=residual('rb',4096),pathOwn=residual('pathOwn'),heatOwn=residual('heatOwn'),
          prior=residual('prior'),teacher=residual('teacher'),all1=residual('all',1024,90),all=residual('all'),
          fm8=flow('fm',8192),fcflow=flow('force_clock/prior3'),
          untrimmed=residual('untrimmed'),rawFixed=residual('joint'),heatFixed=residual('heat'),
          hardShort=residual('hard',2048,90),hard4Short=residual('hard',4096,90),
          rb4Long=residual('rb',4096,280),localShort=residual('local',2048,90),
          direct=residual('local',2048,240,32,2,False),linear=linear('local',2048,.03),
          linHard4=linear('hard',4096,.3),linHard8=linear('hard',8192,.1),linRB4=linear('rb',4096,.1),
          fm4=flow('fm',4096,240),cvP=flow('cv_path'),cvF=flow('cv_force_clock'),
          fcstatic=flow('static'),fctime=flow('force_clock/time'),fc08=flow('calibrated'))
NAMES=[*SPECS,'analytic']
def one(m,u):
    import torch
    data=read_data(src(m,u))
    assert seed(m,u)==int(data['seed'])
    s=seed(m,u)+5000
    out={'m':m,'u':u,'seed':s,'torch':str(torch.__version__),'names':np.array(list(SPECS))}
    for name in np.random.default_rng(s+51).permutation(list(SPECS)).tolist():
        cfg=SPECS[name]
        start=time.perf_counter()
        v=algorithm(data,cfg,s)
        v.update(seconds=time.perf_counter()-start)
        out[name]=v
    dump(models(m,u),out)
def train(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    assert 0<=worker<total
    for j,(m,u) in enumerate(CASES):
        if j%total!=worker or models(m,u).exists() or not src(m,u).exists():continue
        start=time.perf_counter()
        one(m,u)
        print(m,u,round(time.perf_counter()-start,3),flush=True)
def small(d,n):
    return {k:v[:n] if isinstance(v,np.ndarray) and v.ndim else (
            {a:b[:n] for a,b in v.items()}if k=='y'else v)for k,v in d.items()}
def evaluate(test,cfg):
    import posterior_score as ps
    if cfg is not None and str(cfg['family'])=='flow':
        a,e=ps.evaluate(test,cfg)
        e[2]*=float(test['amp'])
        return a,e
    fun=rn.evaluate if cfg is None or str(cfg['family'])=='residual' else rl.evaluate_linear
    a=fun(test,cfg,nodes=48,details=True)
    b=fun(small(test,128),cfg,nodes=96,details=True)
    err=np.r_[abs(a[:len(b)]-b).max(0),0.,1.,0.]
    assert np.isfinite(a).all() and np.isfinite(err).all()
    return a,err
def evaluate_case(m,u):
    import posterior_score as ps
    d=load(models(m,u))
    test=read_data(src(m,u),'test')
    assert list(d['names'])==list(SPECS) and int(d['seed'])==seed(m,u)+5000
    assert int(test['seed'])==seed(m,u)+12000
    a=[];e=[];cost=[];peek=[];scores_all=[]
    for name in NAMES:
        t=time.perf_counter()
        z,err=evaluate(test,d.get(name))
        elapsed=time.perf_counter()-t
        v=d.get(name,{})
        a.append(ps.metrics(z,test['theta']));e.append(err);peek.append(z[:128])
        cost.append([elapsed,float(v.get('seconds',0.)),float(v.get('check',0.)),float(v.get('target_moment',0.))])
        scores_all.append(z[:,0])
    dump(scores(m,u),dict(m=m,u=u,seed=seed(m,u),keys=np.array(NAMES),stat=np.array(a),names=np.array(ps.METRICS),
         cost=np.asarray(cost),check=np.array(e),peek=np.stack(peek),z=test['z'][:128],cov=np.cov(scores_all)))
def score(worker=0,total=1):
    assert 0<=worker<total
    for j,(m,u) in enumerate(CASES):
        if j%total!=worker or scores(m,u).exists() or not models(m,u).exists():continue
        t=time.perf_counter();evaluate_case(m,u)
        print(m,u,round(time.perf_counter()-t,2),flush=True)
def report():
    rows=[];means=[];pairs=[];times=[]
    for m,u in CASES:
        t=load(scores(m,u))
        assert t['seed']==seed(m,u) and list(t['keys'])==NAMES
        assert t['stat'].shape==(len(NAMES),9) and abs(t['stat'][:,1]**2-np.diag(t['cov'])).max()<1.e-9
        for i,name in enumerate(NAMES):
            rows.append(dict(m=m,u=u,key=name,**dict(zip(t['names'],t['stat'][i]))))
            c=t['cost'][i];err=t['check'][i]
            times.append(dict(m=m,u=u,key=name,eval_s=c[0],fit_s=c[1],export=c[2],second=c[3],
                              log_density=err[0],cdf=err[1],average=err[2],minjac=err[4]))
    for m in (1,2,3):
        for metric in t['names']:
            def get(key):
                vals=[v for v in rows if v['m']==m and v['key']==key]
                assert [v['u']for v in vals]==list(range(R))
                return np.array([v[metric]for v in vals])
            for k in NAMES:
                x=get(k)
                mid,lo,hi=ci(x)
                means.append(dict(m=m,key=k,metric=metric,mean=mid,lo=lo,hi=hi))
                if k==MAIN or metric not in ('gain','mse','mae','KS','coverage90'):continue
                v=get(MAIN)-x
                d,l,h=ci(v);nz=int((v!=0).sum());npos=int((v>0.).sum())
                p=ttest_1samp(v,0.).pvalue if v.std()>1.e-14 else float(abs(d)<1.e-14)
                s=binomtest(npos,nz).pvalue if nz else 1.
                pairs.append(dict(m=m,key=MAIN,other=k,metric=metric,delta=d,lo=l,hi=h,plus=npos,nz=nz,
                           p=p,sign=s,primary=int(k in REF and metric=='gain'),holm='',holm_sign=''))
    assert adjust(pairs)==39
    sig=[dict(x,p=x['sign'])for x in pairs]
    assert adjust(sig)==39
    for x,y in zip(pairs,sig):x['holm_sign']=y['holm']
    save('efficiency_runs',rows);save('efficiency_means',means);save('efficiency_comparison',pairs)
    save('efficiency_numerics',times)
    for r in pairs:
        if r['primary']:print(r['m'],r['other'],*[round(float(r[k]),6)for k in ('delta','lo','hi','plus','holm')])
    for k in ('holm','holm_sign'):
        print(k,'better/worse',*[sum(z['primary'] and z[k]<.05 and j*z['delta']>0. for z in pairs)for j in (1.,-1.)])
if __name__=='__main__':{'train':train,'score':score,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
