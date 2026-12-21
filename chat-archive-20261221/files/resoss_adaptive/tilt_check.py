"""Post hoc check of identical tilted locations for learned policies only.

No probe method is used: a pilot would need extra solves at non-tilted locations.
All means average over separately deployed networks, without ensembling scores.
"""
from mixed_report import *
TILT_NAMES=('field','real','first','raw','tree','smallfield','smallreal','n21')
TILT_PAIRS=[('field',j)for j in ('real','first','raw','tree','n21')]+[('smallfield','smallreal')]
def run():
    models=load_b_models()
    orig={(q['group'],int(q['r'])):q for q in table('mixed_runs')if q['name']=='field_tilt'}
    rows=[]
    for r in range(20):
        repeat=load(refit_file(r))
        for k in C_KEYS:
            a=load(c_path(k,r))
            validate(a,k,r)
            ref=a['ref']
            margin=np.abs(ref[:,0]-ref[:,1])
            for n in TILT_NAMES:
                vals=[ref]
                for j in range(n_init(n)):
                    h=c_assign(a,models,repeat,n,j)
                    assert (LEVELS[h].sum(0)==BATCH*21).all()
                    vals.append(candidate(a,n+'_tilt',h))
                v=row_metrics(np.stack(vals),a['position'])
                for m in v:v[m]=v[m][1:]
                err=v['density']
                assert (v['posterior']<=err*.5+1.e-12).all()
                cert=(margin>2*err)
                assert (v['changed'][cert]==0.).all()
                line=dict(group=k,r=r,name=n,**{m:v[m].mean()for m in ('density','posterior','truth','accuracy','changed')},
                      uncertified=(~cert).mean(),exceed=(v['posterior']>.01).mean(),
                      tail=v['posterior'].max(),worst=v['more'].max())
                if n=='field':
                    for m in ('density','posterior','truth','accuracy','changed'):
                        assert abs(line[m]-float(orig[k,r][m]))<1.e-12
                rows.append(line)
        if r%5==4:print('complete',r+1,flush=True)
    assert len(rows)==640
    save('tilt_runs',rows)
    means=[];tests=[]
    for g,keys in [('main',C_KEYS),('drop_C2',('C1','C3','C4'))]:
        def sel(n,k):return np.array([q[k]for q in rows if q['name']==n and q['group']in keys]).reshape(20,len(keys))
        for n in TILT_NAMES:
            line=dict(group=g,name=n,**{m:(sel(n,m).max()if m in ('tail','worst')else sel(n,m).mean())
                           for m in rows[0]if m not in ('group','r','name')})
            means.append(line)
            print(g,n,'D P uncert changed tail',*[round(line[m],9)for m in ('density','posterior','uncertified','changed','tail')])
        for first,second in TILT_PAIRS:
            for metric in ('density','posterior','truth','accuracy'):
                x=sel(first,metric).mean(1);y=sel(second,metric).mean(1)
                tests.append(dict(group=g,first=first,second=second,metric=metric,mean1=x.mean(),mean2=y.mean(),
                                 **contrast(y-x if metric in ('density','posterior')else x-y)))
    assert len(tests)==48
    prob(tests)
    save('tilt_means',means);save('tilt_tests',tests)
    for u in tests:
        if u['both']:print(u['group'],u['first'],u['second'],u['metric'],u['wins'],u['both'])
if __name__=='__main__':run()
