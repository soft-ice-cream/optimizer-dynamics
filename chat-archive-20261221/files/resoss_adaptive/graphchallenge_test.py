"""Paired out-of-sample check of frozen observation-only calibrations."""
from graphchallenge_mixture import *
from graphchallenge_fast import fastbp
import replay_plan as plan
from scipy.stats import binomtest,ttest_1samp
from paired_stats import adjust
DIR=ROOT/'graphchallenge_locked'
CASES=[(u,i) for u in range(16) for i in (1,3,0,2,4)]
# Set once from graphchallenge_scale_dev. Development draws never enter scoring.
GAIN=.94
KEYS=('moment','empirical','calibrated')

def cached(u,i):
    return DIR/f'{u:02}_{i}.npz'
def score_pair(y,tr,cal):
    for k in KEYS:
        if k=='moment':
            f=lambda y:simple(y,cal,False)
        else:
            factor=1. if k=='empirical' else GAIN
            f=lambda y:fastbp(potential(y,cal,atten=factor),y.shape[1])
        yield k,apply(y,f,batch=128 if y.shape[1]==5 else 40)
def runone(u,i):
    if cached(u,i).exists():return
    tr,y,target=observations(i,u)
    src=load(plan.SCORES/f'{u:02}_{i}.npz')
    assert np.array_equal(src['labels'],target[:64])
    assert src['seed']==base(u,1 if i==4 else i)
    path=plan.folder(u,1 if i==4 else i)/('test10.npz'if i==4 else 'test.npz')
    if path.is_file():
        with np.load(path) as d:assert np.array_equal(target,d['target'])
    start=time.perf_counter()
    cal=calibration(tr)
    seconds=[time.perf_counter()-start]
    records=[];curve=[];peek=[]
    score_time=time.perf_counter()
    for key,pred in score_pair(y,tr,cal):
        seconds.append(time.perf_counter()-score_time)
        records.append(list(metric(target,pred).values()))
        curve.append(np.logaddexp(0.,pred*(1.-2.*target)).mean(1))
        peek.append(pred[:64])
        score_time=time.perf_counter()
    np.savez(cached(u,i),u=u,i=i,keys=np.array(KEYS),matrix=np.array(records),loss=np.stack(curve,1),
             labels=target[:64],peek=np.stack(peek,-1),seconds=seconds,gain=GAIN,
             **{k:v for k,v in cal.items()if k!='cfg'})
    print(u,i,round(time.perf_counter()-start,3),flush=True)
def report():
    rows=[];means=[];comparisons=[];cal=[]
    for i in range(5):
        for u in range(16):
            x=load(cached(u,i));w=load(plan.SCORES/f'{u:02}_{i}.npz')
            assert np.array_equal(x['labels'],w['labels'])
            assert list(x['keys'])==list(KEYS) and x['gain']==GAIN
            assert np.allclose(x['matrix'][:,0],x['loss'].mean(0),rtol=0.,atol=1.e-12)
            for k,v in zip(list(x['keys'])+list(w['methods']),np.concatenate([x['matrix'],w['matrix']])):
                rows.append(dict(i=i,u=u,key=k,loss=v[0],auc=v[1],acc=v[2]))
            cal.append(dict(i=i,u=u,**{k:x[k].item()for k in ('heat','gamma','spin','dtune')},
                        r_mean=x['r_mix']@x['r_grid'],a_mean=x['a_mix']@x['a_grid'],
                        train=x['seconds'][0],**{k:s for k,s in zip(KEYS,x['seconds'][1:])}))
        for metric_name in ('loss','auc','acc'):
            def val(key):
                out=[r[metric_name]for r in rows if r['i']==i and r['key']==key]
                assert len(out)==16
                return np.array(out)
            for key in KEYS+('wave','real','bp'):
                x=val(key);mid,lo,hi=ci(x)
                means.append(dict(i=i,key=key,metric=metric_name,mean=mid,lo=lo,hi=hi))
            for k in KEYS:
                for ref in ('wave','real','bp'):
                    a=val(k);b=val(ref)
                    d=(b-a) if metric_name=='loss' else (a-b)
                    mid,lo,hi=ci(d)
                    p=ttest_1samp(d,0.).pvalue
                    w=int(np.sum(d>0.));n=int(np.sum(d!=0.))
                    comparisons.append(dict(i=i,key=k,ref=ref,metric=metric_name,delta=mid,lo=lo,hi=hi,
                          wins=w,nz=n,p=p,sign=binomtest(w,n).pvalue if n else 1.,primary=int(metric_name=='loss'),holm='',holm_sign=''))
    assert adjust(comparisons)==45
    s=[dict(a,p=a['sign']) for a in comparisons]
    assert adjust(s)==45
    for a,b in zip(comparisons,s):a['holm_sign']=b['holm']
    for name,records in [('seeds',rows),('means',means),('tests',comparisons),('params',cal)]:
        save('graphchallenge_'+name,records)
    for a in comparisons:
        if a['primary'] and a['ref']=='wave':
            print(a['i'],a['key'],*[round(float(a[k]),8)for k in ('delta','lo','hi','wins','holm','holm_sign')])
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='report':report()
    else:
        DIR.mkdir(exist_ok=True)
        q,n=(0,1) if len(sys.argv)<2 else map(int,sys.argv[1:])
        for u,i in CASES:
            if u%n==q:runone(u,i)
