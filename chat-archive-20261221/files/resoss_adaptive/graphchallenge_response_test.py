"""Training on independent recordings only; paired with the previous challenges."""
from graphchallenge_response import *
import graphchallenge_test as gt
import replay_plan as plan
from scipy.stats import binomtest,ttest_1samp
from paired_stats import adjust
DIR=ROOT/'graphchallenge_response_locked'
KEYS=('empirical','scaled','bartlett','pair','channel')
def path(u,i):
    return DIR/f'{u:02}_{i}.npz'
def seed(u,i):
    return 1883000000+50000*u+1000*(1 if i==4 else i)
def runone(u,i):
    if path(u,i).exists():return
    tr,y,target=observations(i,u)
    src=load(gt.cached(u,i))
    assert np.array_equal(src['labels'],target[:64])
    t=time.perf_counter()
    cal,fit=calibrate(tr,seed(u,i))
    train_s=time.perf_counter()-t
    out={k:[]for k in KEYS}
    size=128 if i!=4 else 48
    t=time.perf_counter()
    for a in range(0,len(y),size):
        F=factors(y[a:a+size],cal)
        for k in KEYS:out[k].append(apply_calibration(F,fit,k))
    duration=time.perf_counter()-t
    scores=[np.concatenate(w)for w in out.values()]
    vals=np.array([list(metric(target,v).values())for v in scores])
    curve=np.stack([np.logaddexp(0.,v*(1.-2.*target)).mean(1)for v in scores],1)
    err=abs(curve[:,:2]-src['loss'][:,1:]).max()
    assert err<1.e-10 and np.max(abs(vals[:2]-src['matrix'][1:]))<1.e-9
    np.savez(path(u,i),i=i,u=u,seed=seed(u,i),matrix=vals,loss=curve,seconds=train_s,eval_s=duration,
             keys=np.array(KEYS),error=err,**fit)
    print(u,i,round(train_s,2),round(duration,2),flush=True)
def report():
    rows=[];params=[];means=[];pairs=[]
    for i in range(5):
        for u in range(16):
            x=load(path(u,i));src=load(plan.SCORES/f'{u:02}_{i}.npz')
            base=src['matrix'][list(src['methods']).index('wave')]
            assert np.allclose(x['matrix'][:,0],x['loss'].mean(0),rtol=0.,atol=1.e-11)
            for k,v in zip(KEYS+('wave',),np.vstack([x['matrix'],base])):
                rows.append(dict(i=i,u=u,key=k,loss=v[0],auc=v[1],acc=v[2]))
            params.append(dict(i=i,u=u,seed=x['seed'].item(),seconds=x['seconds'].item(),eval=x['eval_s'].item(),
                err=x['error'].item(),pair_gain=x['pair_gain'].item(),pair_temp=x['pair_temperature'].item(),
                gain_r=x['gain'][0],gain_a=x['gain'][1],temp_r=x['temperature'][0],temp_a=x['temperature'][1],
                C_r=x['C'][0],C_a=x['C'][1],H_r=x['H'][0],H_a=x['H'][1],U_r=x['U'][0,0],U_a=x['U'][1,1],cov=x['U'][0,1]))
        for metric_name in ('loss','auc','acc'):
            def val(k):
                vals=[r[metric_name]for r in rows if r['i']==i and r['key']==k]
                assert len(vals)==16
                return np.array(vals)
            for k in KEYS+('wave',):
                mid,lo,hi=ci(val(k));means.append(dict(i=i,key=k,metric=metric_name,mean=mid,lo=lo,hi=hi))
            for k in KEYS[2:]:
                for ref in ('empirical','wave'):
                    delta=(val(ref)-val(k))*(1 if metric_name=='loss'else -1)
                    mid,lo,hi=ci(delta)
                    p=ttest_1samp(delta,0.).pvalue
                    w=int((delta>0.).sum());n=int((delta!=0.).sum())
                    pairs.append(dict(i=i,key=k,ref=ref,metric=metric_name,delta=mid,lo=lo,hi=hi,
                                     wins=w,p=p,sign=binomtest(w,n).pvalue if n else 1.,
                                     primary=int(metric_name=='loss'),holm='',holm_sign=''))
    assert adjust(pairs)==30
    x=[dict(a,p=a['sign']) for a in pairs]
    assert adjust(x)==30
    for a,b in zip(pairs,x):a['holm_sign']=b['holm']
    for key,v in [('seeds',rows),('params',params),('means',means),('tests',pairs)]:
        save('graphchallenge_response_'+key,v)
    print('max replication error',max(a['err']for a in params))
    for a in pairs:
        if a['primary']and a['ref']=='empirical':
            print(a['i'],a['key'],*[round(float(a[k]),7)for k in ('delta','lo','hi','wins','holm','holm_sign')])
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if sys.argv[1:] and sys.argv[1]=='report':report()
    else:
        q,n=(0,1) if len(sys.argv)<2 else map(int,sys.argv[1:])
        for u,i in gt.CASES:
            if u%n==q:runone(u,i)
