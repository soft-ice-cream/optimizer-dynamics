"""Frozen displacement-filter challengers on the original replay cases."""
from graphchallenge_rawmix import *
from graphchallenge_tensor import evaluate
import graphchallenge_test as gt
import graphchallenge_response_test as rt
from scipy.stats import binomtest,ttest_1samp
from paired_stats import adjust
DIR=ROOT/'graphchallenge_raw_locked'
KEYS=('raw','raw97')
GAINS=(1.,.97)
def path(u,i):return DIR/f'{u:02}_{i}.npz'
def infer(y,cal,gain=1.):
    return fastbp(evaluate(tables(y,cal)[:,:,None],gain),y.shape[1])
def runone(u,i):
    if path(u,i).is_file():return
    train,y,t=observations(i,u)
    base=load(gt.cached(u,i))
    assert np.array_equal(t[:64],base['labels'])
    now=time.perf_counter()
    cal=calibration(train)
    size=96 if i!=4 else 24
    out=[[]for _ in KEYS]
    err=0.
    for j in range(0,len(y),size):
        F=tables(y[j:j+size],cal)
        for k,a in enumerate(GAINS):
            p=fastbp(evaluate(F[:,:,None],a),y.shape[1])
            out[k].append(p)
            if j==0:err=max(err,abs(combine(F[:4],a)-p[:4]).max())
    err=float(err);assert err<1.e-8
    preds=[np.concatenate(p)for p in out]
    vals=np.array([list(metric(t,v).values())for v in preds])
    losses=np.stack([np.logaddexp(0.,v*(1.-2.*t)).mean(1)for v in preds],axis=1)
    dt=time.perf_counter()-now
    np.savez(path(u,i),i=i,u=u,loss=losses,matrix=vals,gain=GAINS,keys=KEYS,error=err,seconds=dt)
    print(u,i,round(dt,3),[round(float(v),6)for v in vals[:,0]],flush=True)
def report():
    seed=[];stats=[];means=[];tests=[]
    refs=('empirical','scaled','pair','wave')
    for i in range(5):
        for u in range(16):
            x=load(path(u,i))
            y=load(rt.path(u,i))
            z=load(gt.plan.SCORES/f'{u:02}_{i}.npz')
            assert np.allclose(x['loss'].mean(0),x['matrix'][:,0],rtol=0.,atol=1.e-12)
            assert list(x['gain'])==list(GAINS) and list(x['keys'])==list(KEYS)
            w=z['matrix'][list(z['methods']).index('wave')]
            vals=np.vstack([x['matrix'],y['matrix'][[list(y['keys']).index(v)for v in refs[:3]]],w])
            for k,v in zip(KEYS+refs,vals):
                seed.append(dict(i=i,u=u,key=k,loss=v[0],auc=v[1],acc=v[2]))
            stats.append(dict(i=i,u=u,error=x['error'].item(),seconds=x['seconds'].item()))
        for met in ('loss','auc','acc'):
            def get(k):return np.array([r[met]for r in seed if r['i']==i and r['key']==k])
            for k in KEYS+refs:
                m,l,h=ci(get(k))
                means.append(dict(i=i,key=k,metric=met,mean=m,lo=l,hi=h))
            for k in KEYS:
                for ref in refs:
                    d=(get(ref)-get(k))*(1 if met=='loss' else -1)
                    m,l,h=ci(d);w=int(np.sum(d>0.));n=int(np.sum(d!=0.))
                    tests.append(dict(i=i,key=k,ref=ref,metric=met,delta=m,lo=l,hi=h,wins=w,
                                      n=n,p=ttest_1samp(d,0.).pvalue,
                                      sign=binomtest(w,n).pvalue if n else 1.,
                                      primary=int(met=='loss'),holm='',holm_sign=''))
    assert adjust(tests)==40
    sig=[dict(a,p=a['sign'])for a in tests]
    assert adjust(sig)==40
    for a,b in zip(tests,sig):a['holm_sign']=b['holm']
    for k,v in [('seeds',seed),('params',stats),('means',means),('tests',tests)]:
        save('graphchallenge_raw_'+k,v)
    for a in tests:
        if a['primary'] and a['ref']=='scaled':
            print(a['i'],a['key'],*[round(float(a[j]),6)for j in ('delta','lo','hi','wins','holm','holm_sign')])
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if sys.argv[1:] and sys.argv[1]=='report':report()
    else:
        q,n=(0,1)if len(sys.argv)<2 else map(int,sys.argv[1:])
        for u,i in gt.CASES:
            if u%n==q:runone(u,i)
