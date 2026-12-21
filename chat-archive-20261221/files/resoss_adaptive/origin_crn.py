"""Post-hoc common-random-number control. Does not use simulator-score unbiasedness.

Use log-grid centered posterior means and the original hard held-out risk.
No training or tuning is performed. The null model sees the identical innovations.
"""
from origin_fit import *
from paired_stats import adjust
from scipy.stats import ttest_1samp,binomtest
from scipy.special import softmax
def target(c):return ROOT/'origin_crn'/key(*c)
def control(c):
    from period_bounded import simulate
    from period_core import draws
    m,i,u=c
    tau=TGRID[i]
    s=seed(*c)+12000
    cfg=load(models(*c));prev=load(scores(*c))
    assert int(prev['seed'])==s-12000
    theta=[];null=[]
    for j in range(32):
        d=draws(256,K,m,s+j)
        t=coupling(np.random.default_rng(s+1000+j).normal(size=256))[0]
        z=simulate(d,m,0.,tau)[0]
        theta.append(t)
        null.append(z)
    t=np.concatenate(theta)
    x=pr.features(np.concatenate(null),m,tau)
    te=read_data(c,False)
    assert np.array_equal(t,te['theta'])
    b=net.setup(dict(theta=t,y=x),48)
    result=[]
    y0=AMP*(softmax(b['lp']+b['lw'],axis=1)@b['z'])
    for j,k in enumerate(NAMES):
        if k=='analytic':
            result.append((0.,0.));continue
        a=net.output(x,cfg[k])
        avg=AMP*(softmax(a@b['P']+b['lp']+b['lw'],axis=1)@b['z'])
        result.append([-(b['sample']*a).sum(1).mean(),2.*np.mean(t*(avg-y0))])
    v=np.array(result)
    meas=prev['stat'][:,[1,4]]+v
    dump(target(c),dict(m=m,i=i,u=u,seed=s,control=v,stat=meas,keys=np.array(NAMES)))
def run(worker=0,total=1):
    for j,c in enumerate(CASES):
        if j%total!=worker or target(c).exists():continue
        w=time.perf_counter();control(c)
        print(j,c,round(time.perf_counter()-w,2),flush=True)
def report():
    rows=[];tests=[];checks=[]
    lookup={(int(v['m']),int(v['i']),int(v['u']),v['key']):v for v in table('origin_runs')}
    for i,tau in enumerate(TGRID):
        for m in (1,2,3):
            z=[load(target((m,i,u)))for u in range(R)]
            assert all(list(v['keys'])==NAMES and int(v['seed'])==seed(m,i,u)+12000 for u,v in enumerate(z))
            a=np.stack([v['stat']for v in z])
            for u,v in enumerate(z):
                for j,k in enumerate(NAMES):
                    rows.append(dict(m=m,i=i,tau=tau,u=u,key=k,crn=a[u,j,0],mse=a[u,j,1],
                           log_adjust=v['control'][j,0],mse_adjust=v['control'][j,1]))
            for name in ('origin','reduced'):
                j=NAMES.index(name)
                others=REF if name=='origin'else ('minimum','oldall','joint','incumbent','rb8','hard8','analytic')
                for k in others:
                    l=NAMES.index(k)
                    for e,metric in enumerate(('gain','mse')):
                        x=a[:,j,e]-a[:,l,e]
                        d,lo,hi=ci(x)
                        bs=dict(m=m,i=i,tau=tau,key=name,other=k,metric=metric)
                        tests.append(dict(**bs,delta=d,lo=lo,hi=hi,plus=(x>0.).sum(),
                              p=ttest_1samp(x,0.).pvalue,sign=binomtest((x>0.).sum(),len(x)).pvalue,
                              primary=1,holm='',holm_sign=''))
                        def get(w,tag):return np.array([float(lookup[m,i,r,w][tag])for r in range(R)])
                        tag='mse_joint' if e else 'joint'
                        delta=x-(get(name,tag)-get(k,tag))
                        d,lo,hi=ci(delta)
                        checks.append(dict(**bs,delta=d,lo=lo,hi=hi,p=ttest_1samp(delta,0.).pvalue,
                                     primary=1,holm=''))
    for name in ('origin','reduced'):
        for metric in ('gain','mse'):
            seq=[z for z in tests if z['key']==name and z['metric']==metric]
            adjust(seq)
            alt=[dict(z,p=z['sign'])for z in seq]
            adjust(alt)
            for x,y in zip(seq,alt):x['holm_sign']=y['holm']
            print(name,metric,len(seq),*[sum(v['holm']<.05 and s*v['delta']>0. for v in seq)for s in (1.,-1.)])
    adjust(checks)
    print('consistency',sum(z['holm']<.05 for z in checks))
    save('origin_crn_runs',rows);save('origin_crn_pairs',tests);save('origin_crn_agreement',checks)
if __name__=='__main__':{'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
