"""Matched calibration check for the displacement-filter likelihood."""
from graphchallenge_rawresponse import *
import graphchallenge_rawtest as gr
from scipy.stats import binomtest,ttest_1samp
from paired_stats import adjust
DIR=ROOT/'graphchallenge_rawresponse_locked'
KEYS=('raw','raw97','response','gain','temperature')
def seed(u,i):return 1888000000+50000*u+1000*(1 if i==4 else i)
def path(u,i):return DIR/f'{u:02}_{i}.npz'
def one(u,i):
    if path(u,i).exists():return
    tr,y,t=observations(i,u)
    x=load(gr.gt.cached(u,i))
    assert np.array_equal(x['labels'],t[:64])
    start=time.perf_counter()
    if i==4 and path(u,1).is_file():
        sr=load(path(u,1))
        cal=calibration(tr)
        fit={k:sr[k].item()for k in ('gain','beta','H','C','info')}
    else:cal,fit=calibrate_raw(tr,seed(u,i))
    train_s=time.perf_counter()-start
    t0=time.perf_counter()
    pred={k:[]for k in KEYS}
    batch=96 if i!=4 else 32
    for j in range(0,len(y),batch):
        F=tables(y[j:j+batch],cal)[:,:,None]
        for k in KEYS:pred[k].append(infer(F,fit,k))
    values=[np.concatenate(v)for v in pred.values()]
    matrix=np.array([list(metric(t,v).values())for v in values])
    curve=np.stack([np.logaddexp(0.,v*(1.-2.*t)).mean(1)for v in values],axis=1)
    eval_s=time.perf_counter()-t0
    np.savez(path(u,i),u=u,i=i,seed=seed(u,i),keys=KEYS,matrix=matrix,loss=curve,
             train_s=train_s,eval_s=eval_s,**fit)
    print(u,i,round(train_s,3),round(eval_s,3),round(float(fit['gain']),5),round(float(fit['beta']),5),
          [round(float(a),6)for a in matrix[:,0]],flush=True)
def report():
    records=[];stats=[];tests=[];means=[]
    for i in range(5):
        for u in range(16):
            x=load(path(u,i));ref=load(gr.path(u,i))
            assert list(x['keys'])==list(KEYS)
            err=abs(x['loss'][:,:2]-ref['loss']).max()
            assert err<1.e-10 and np.allclose(x['loss'].mean(0),x['matrix'][:,0],atol=1.e-12,rtol=0.)
            stats.append(dict(i=i,u=u,error=err,**{k:x[k].item()for k in ('seed','gain','beta','H','C','info','train_s','eval_s')}))
            for k,v in zip(KEYS,x['matrix']):
                records.append(dict(i=i,u=u,key=k,loss=v[0],auc=v[1],acc=v[2]))
        for met in ('loss','auc','acc'):
            def get(k):return np.array([r[met]for r in records if r['i']==i and r['key']==k])
            for k in KEYS:
                m,l,h=ci(get(k))
                means.append(dict(i=i,key=k,metric=met,mean=m,lo=l,hi=h))
            for k in KEYS[2:]:
                for ref in KEYS[:2]:
                    d=(get(ref)-get(k))*(1 if met=='loss'else -1)
                    m,l,h=ci(d);w=int(np.sum(d>0.));n=int(np.sum(d!=0.))
                    tests.append(dict(i=i,key=k,ref=ref,metric=met,delta=m,lo=l,hi=h,wins=w,
                                      n=n,p=ttest_1samp(d,0.).pvalue,sign=binomtest(w,n).pvalue if n else 1.,
                                      primary=int(met=='loss'),holm='',holm_sign=''))
    assert adjust(tests)==30
    alt=[dict(a,p=a['sign'])for a in tests];assert adjust(alt)==30
    for a,b in zip(tests,alt):a['holm_sign']=b['holm']
    for k,v in [('seeds',records),('params',stats),('means',means),('tests',tests)]:
        save('graphchallenge_rawresponse_'+k,v)
    for a in tests:
        if a['primary']and a['ref']=='raw':
            print(a['i'],a['key'],*[round(float(a[k]),7)for k in ('delta','lo','hi','wins','holm','holm_sign')])
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if sys.argv[1:]and sys.argv[1]=='report':report()
    else:
        q,n=(0,1)if len(sys.argv)<2 else map(int,sys.argv[1:])
        for u,i in gr.gt.CASES:
            if u%n==q:one(u,i)
