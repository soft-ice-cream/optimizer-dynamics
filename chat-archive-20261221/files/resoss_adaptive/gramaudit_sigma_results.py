"""Audit paired true-risk differences, deployment clipping, and multiplicity."""
from common import np,table,save
from scipy.stats import t as student,binomtest
from gramaudit_sigma_fit import MAIN,CASES,REPS,FEATS,TRAIN,TEST


FAMILIES={'main':('k128','iid64'),'reference':('pair','prior','large','teacher')}


def describe(v):
    n=len(v)
    avg=np.mean(v)
    se=np.std(v,ddof=1)/np.sqrt(n)
    width=student.ppf(.975,n-1)*se
    good=int(np.sum(v>0.))
    bad=int(np.sum(v<0.))
    t=2.*student.sf(abs(avg)/se,n-1)if se>0. else float(avg==0.)
    p=binomtest(good,good+bad).pvalue if good+bad else 1.
    return dict(gain=avg,se=se,lower=avg-width,upper=avg+width,
                wins=good,losses=bad,p_t=t,p_sign=p)


def holm(rows,key):
    p=np.array([x[key]for x in rows])
    order=np.argsort(p,kind='stable')
    q=np.minimum(1.,np.maximum.accumulate(np.arange(len(p),0,-1)*p[order]))
    for i,u in zip(order,q):
        rows[i][key+'_holm']=u


def load_all():
    data=table('gramaudit_sigma_fit_0')+table('gramaudit_sigma_fit_1')
    assert len(data)==len(CASES)*len(FEATS)*REPS
    seen=set()
    for i in range(len(CASES)):
        for j in range(REPS):
            seed=MAIN+i*6000+j*120
            used={seed+a+5*k+h for a,n in ((0,TRAIN),(20,TEST))
                  for k in range(n//128)for h in range(4)}
            used.add(seed+100)
            assert not seen&used and max(used)<3180851000
            seen|=used
    assert max(float(z['inv_error'])for z in data)<1.e-10
    assert max(float(z['fit_error'])for z in data)<1.e-10
    return data,len(seen)


def run():
    raw,seed_count=load_all()
    rows=[]
    means=[]
    checks=[]
    for i,(K,m,la) in enumerate(CASES):
        for feature in FEATS:
            z=[r for r in raw if int(r['i'])==i and r['feature']==feature]
            assert sorted(int(r['rep'])for r in z)==list(range(REPS))
            for r in z:
                j=int(r['rep'])
                assert int(r['seed'])==MAIN+i*6000+j*120
                assert (int(r['K']),int(r['m']),float(r['la']))==(K,m,la)
            col=lambda k:np.array([float(r[k])for r in z])
            group=dict(i=i,K=K,m=m,la=la,feature=feature,reps=REPS,n=TRAIN,test=TEST)
            out=dict(group)
            for k in list(z[0])[list(z[0]).index('ridge'):]:
                v=col(k)
                assert np.isfinite(v).all()
                out[k]=v.mean()
                out[k+'_se']=v.std(ddof=1)/np.sqrt(REPS)
            for k in ('64','128'):
                assert np.min(col('gain'+k))>=0. and np.min(col('gap'+k))>=0.
                out['efficiency'+k]=out['gain'+k]/(out['gain'+k]+out['gap'+k])
            assert np.max(abs(col('primary128')-col('known128')+col('anti64')))<2.e-12
            assert np.max(abs(col('primaryiid')-col('iid64')+col('anti64')))<2.e-12
            out['relative64']=out['gain64']/out['known64']
            means.append(out)
            for family,methods in FAMILIES.items():
                for base in methods:
                    direct=col('raw_'+base)-col('raw_a64')
                    clip=col('clip_'+base)-col('clip_a64')
                    value={'k128':col('primary128'),'iid64':col('primaryiid')}.get(base,direct)
                    stats=describe(value)
                    row=dict(**group,family=family,base=base,**stats,
                             relative=stats['gain']/out['raw_'+base],
                             raw_gain=direct.mean(),raw_se=direct.std(ddof=1)/np.sqrt(REPS),
                             raw_wins=np.sum(direct>0.),clip_gain=clip.mean(),
                             clip_se=clip.std(ddof=1)/np.sqrt(REPS),clip_wins=np.sum(clip>0.))
                    rows.append(row)
            for baseline,label in (('k64','gain64'),('iid64','primaryiid'),('k128','primary128')):
                delta=col('raw_'+baseline)-col('raw_a64')-col(label)
                st=describe(delta)
                checks.append(dict(**group,method=baseline,**st))
    for family,n in (('main',32),('reference',64)):
        group=[t for t in rows if t['family']==family]
        assert len(group)==n
        for key in ('p_t','p_sign'):holm(group,key)
    for key in ('p_t','p_sign'):holm(checks,key)
    save('gramaudit_sigma_fit_means',means)
    save('gramaudit_sigma_fit_tests',rows)
    save('gramaudit_sigma_fit_consistency',checks)
    totals=[]
    for family,methods in FAMILIES.items():
        for base in (*methods,'all'):
            for feature in ('channels','network','all'):
                group=[t for t in rows if t['family']==family and
                       (base=='all' or t['base']==base) and (feature=='all' or t['feature']==feature)]
                scores=[]
                for q in group:
                    t=np.sign(q['gain'])*(q['p_t_holm']<.05)
                    s=np.sign(q['wins']-q['losses'])*(q['p_sign_holm']<.05)
                    scores.append((t,s,t if s==t else 0.))
                z=np.array(scores)
                row=dict(family=family,baseline=base,feature=feature,n=len(group))
                for j,k in enumerate(('t','sign','both')):
                    row[k+'_pos']=np.sum(z[:,j]>0.)
                    row[k+'_neg']=np.sum(z[:,j]<0.)
                for key in ('gain','relative','raw_gain','clip_gain'):
                    x=np.array([a[key]for a in group])
                    row[key+'_pos']=np.sum(x>0.)
                    row[key+'_min']=x.min()
                    row[key+'_max']=x.max()
                totals.append(row)
                if feature=='all':
                    print(family,base,len(group),row['t_pos'],row['t_neg'],
                          row['sign_pos'],row['sign_neg'],row['both_pos'],row['both_neg'])
    save('gramaudit_sigma_fit_totals',totals)
    print('unique seeds',seed_count,'min mean discrepancy p',min(x['p_t_holm']for x in checks))


if __name__=='__main__':run()
