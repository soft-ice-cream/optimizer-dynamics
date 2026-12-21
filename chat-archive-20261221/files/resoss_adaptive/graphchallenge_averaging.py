"""Fresh paired check: what is learned by empirical Bayes and what is lost to averaging?
All choices, tests and seed allocation fixed before generating this set.
"""
from graphchallenge_rawmix import *
from graphchallenge_tensor import evaluate,factors
from scipy.stats import binomtest,ttest_1samp
from paired_stats import adjust
DIR=ROOT/'graphchallenge_averaging_locked'
KEYS=('frame','raw','force','noise','both','one')
# Difference positive = lower BCE for the candidate on the left.
CHECKS=(('raw','frame'),('both','frame'),('raw','both'),('raw','force'),
        ('raw','noise'),('force','both'),('noise','both'),('raw','one'))
REPS=16;BATCH=1024
def path(u,i):return DIR/f'{u:02}_{i}.npz'
def seed(u,i):return 1890000000+400000*u+50000*i
def score(y,cal,k):
    if k=='frame':E=evaluate(factors(y,cal))
    elif k=='one':
        z=measurements(y,blend=.15)
        E=direct(z,cal,cal['heat'],cal['spin'],ito=0.)
    else:
        F=tables(y,cal,average_force=k in ('force','both'),average_noise=k in ('noise','both'))
        E=evaluate(F[:,:,None])
    return fastbp(E,y.shape[1])
def one(u,i):
    if path(u,i).is_file():return
    tic=time.perf_counter()
    tr,y,t=observations(i,start=seed(u,0),ntr=BATCH,ntest=BATCH)
    cal=calibration(tr)
    pred=[]
    for k in KEYS:
        pred.append(apply(y,lambda r:score(r,cal,k),batch=96))
    vals=np.array([list(metric(t,p).values())for p in pred])
    curve=np.stack([np.logaddexp(0.,v*(1.-2.*t)).mean(1)for v in pred],axis=1)
    sec=time.perf_counter()-tic
    np.savez(path(u,i),u=u,i=i,seed=seed(u,i),keys=KEYS,loss=curve,matrix=vals,seconds=sec)
    print(u,i,round(sec,2),[round(float(v),6)for v in vals[:,0]],flush=True)
def report():
    rows=[];means=[];tests=[]
    for i in range(4):
        for u in range(REPS):
            x=load(path(u,i))
            assert int(x['seed'])==seed(u,i) and list(x['keys'])==list(KEYS)
            assert np.allclose(x['matrix'][:,0],x['loss'].mean(0),atol=1.e-12,rtol=0.)
            for k,v in zip(KEYS,x['matrix']):
                rows.append(dict(i=i,u=u,seed=seed(u,i),key=k,loss=v[0],auc=v[1],acc=v[2],sec=x['seconds'].item()))
        for met in ('loss','auc','acc'):
            def get(k):return np.array([x[met]for x in rows if x['i']==i and x['key']==k])
            for k in KEYS:
                m,l,h=ci(get(k));means.append(dict(i=i,key=k,metric=met,mean=m,lo=l,hi=h))
            for k,ref in CHECKS:
                d=(get(ref)-get(k))*(1 if met=='loss'else -1)
                m,l,h=ci(d);w=int(np.sum(d>0.));n=int(np.sum(d!=0.))
                tests.append(dict(i=i,key=k,ref=ref,metric=met,delta=m,lo=l,hi=h,wins=w,
                                  n=n,p=ttest_1samp(d,0.).pvalue,sign=binomtest(w,n).pvalue if n else 1.,
                                  primary=int(met=='loss'),holm='',holm_sign=''))
    assert adjust(tests)==32
    alt=[dict(a,p=a['sign'])for a in tests];assert adjust(alt)==32
    for a,b in zip(tests,alt):a['holm_sign']=b['holm']
    for k,v in [('seeds',rows),('means',means),('tests',tests)]:save('graphchallenge_averaging_'+k,v)
    for a in tests:
        if a['primary']:
            print(a['i'],a['key'],a['ref'],*[round(float(a[k]),7)for k in ('delta','lo','hi','wins','holm','holm_sign')])
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if sys.argv[1:] and sys.argv[1]=='report':report()
    else:
        q,n=(0,1)if len(sys.argv)<2 else map(int,sys.argv[1:])
        for u in range(REPS):
            if u%n==q:
                for i in (1,3,0,2):one(u,i)
