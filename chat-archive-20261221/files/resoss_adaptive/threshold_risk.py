"""Exploratory, exact threshold integration on the existing C holdout.

Policy predicts a probability for the SECOND randomly positioned candidate.
The finite reference is a computational comparator, not ground truth.
No new fits and no Monte Carlo approximation of the threshold integral.
"""
from mixed_report import *
from scipy.special import expit
POLS=('field','real','tree')
METHODS=('hybrid','tilt')
def losses(c,q,y):
    # y=1 if the second candidate is correct. Use a uniform threshold in [0,1].
    # Predict second if score>t. False-positive cost t, false-negative cost 1-t.
    e=q-c
    u=np.abs(e)
    mid=(q+c)*.5
    bad=np.where(y==1,e<0,e>0)
    w=np.where(y==1,1-mid,mid)
    harm=u*bad
    gain=u*(~bad)
    severity=harm*w
    saving=gain*w
    net=severity-saving
    assert np.max(abs(net-.5*((q-y)**2-(c-y)**2)))<2.e-15
    assert np.max(abs(harm+gain-u))<1.e-15
    return dict(disagree=u,refcost=.5*u*u,worse=harm,better=gain,
                damage=severity,benefit=saving,net=net,
                high_damage=bad*np.abs(
                      np.maximum(np.where(y==1,1-c,c)-.25,0.)-
                      np.maximum(np.where(y==1,1-q,q)-.25,0.)),
                change50=((q>.5)!=(c>.5)).astype(float),
                worse50=(((q>.5)!=(c>.5))&bad).astype(float),
                change90=((q>.9)!=(c>.9)).astype(float),
                worse90=(((q>.9)!=(c>.9))&bad).astype(float))
def tiny_test():
    c=np.array([.125,.875,.375,.625,.25,.75])
    q=np.array([.875,.125,.125,.875,.25,.25])
    for z in (0,1):
        y=np.full(6,z)
        b=losses(c,q,y)
        # Midpoints, all breakpoints on mesh. Piecewise affine integrals exact.
        t=(np.arange(64)+.5)[:,None]/64
        loss=lambda s:np.where(s>t,(1-z)*t,z*(1.-t))
        gap=loss(q)-loss(c)
        check={'disagree':gap!=0,'worse':gap>0,'better':gap<0,
               'damage':np.maximum(gap,0),'benefit':np.maximum(-gap,0),
               'net':gap,'high_damage':gap>.25,
               'refcost':np.abs(t-c)*((q>t)!=(c>t))}
        for k,a in check.items():assert abs(a.mean(0)-b[k]).max()<2.e-15,k
def calc():
    tiny_test()
    m=load_b_models()
    run=[]
    orig={(q['group'],int(q['r']),q['name']):q for q in table('mixed_runs')}
    ti={(q['group'],int(q['r']),q['name']):q for q in table('tilt_runs')}
    for r in range(20):
        for g in C_KEYS:
            a=load(c_path(g,r))
            validate(a,g,r)
            z=a['ref']
            c=expit(z[:,1]-z[:,0])
            y=a['position']
            assert (c!=.5).all()
            for pol in POLS:
                h=[c_assign(a,m,None,pol,j) for j in range(n_init(pol))]
                for kind in METHODS:
                    name=pol+'_'+kind
                    scores=np.stack([candidate(a,name,s)for s in h])
                    q=expit(scores[:,:,1]-scores[:,:,0])
                    b=losses(c,q,y)
                    u=dict(group=g,r=r,name=name,**{k:v.mean()for k,v in b.items()})
                    ref=orig[g,r,name]if kind=='hybrid'else ti[g,r,pol]
                    assert abs(float(ref['posterior'])-u['disagree'])<2.e-14
                    assert abs(float(ref['changed'])-u['change50'])<2.e-14
                    assert 0<=u['high_damage']<=u['worse']+1.e-14
                    if kind=='hybrid':
                        assert abs((float(orig[g,r,'exact']['neg_brier'])-float(ref['neg_brier']))/2-u['net'])<1.e-14
                    run.append(u)
    assert len(run)==480
    save('threshold_runs',run)
    allv=[];tests=[]
    for g,sel in [('main',C_KEYS),('drop_C2',('C1','C3','C4'))]:
        def vec(n,k):
            return np.array([x[k]for x in run if x['group']in sel and x['name']==n]).reshape(20,len(sel)).mean(1)
        for method in METHODS:
            for p in POLS:
                name=p+'_'+method
                a={k:vec(name,k).mean()for k in run[0]if k not in ('group','r','name')}
                a['severity']=a['damage']/a['worse']
                a['ref_severity']=a['refcost']/a['disagree']
                allv.append(dict(group=g,name=name,**a))
                print(g,name,*[f'{a[k]:.7g}'for k in ('disagree','worse','damage','severity','refcost','net','high_damage')])
            for p in ('real','tree'):
                one='field_'+method;two=p+'_'+method
                for k in ('worse','damage','net','refcost','high_damage','worse50','worse90'):
                    x=vec(one,k);y=vec(two,k)
                    tests.append(dict(group=g,first=one,second=two,metric=k,mean1=x.mean(),mean2=y.mean(),
                                      **contrast(y-x)))
    assert len(tests)==56
    prob(tests)
    save('threshold_means',allv);save('threshold_tests',tests)
    for u in tests:
        if u['both']:print(u['group'],u['first'],u['second'],u['metric'],u['wins'],u['both'])
if __name__=='__main__':calc()
