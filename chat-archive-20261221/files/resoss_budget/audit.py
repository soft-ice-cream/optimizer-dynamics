"""Read-only checks on the saved data, except audit.json. Does not require retraining."""
from repeat import *
import hashlib
def audit():
    prices0=prices()
    ref=load('plan');tab=load('evaluation')
    assert len(ref)==46 and len(tab)==184
    costtime=sum(float(x['seconds']) for x in load('times'))
    rids=0
    for t in (0,1):
        plan=getplan(t)
        best_single=min((float(z['variance']),z['method']) for z in ref if int(z['stress'])==t and z['weight']=='single')
        assert best_single[1]=='orbit'
        for net in ['old','init','mid','late']:
            tb=load('eval_'+net)
            for row in ref:
                if int(row['stress'])!=t:continue
                m=row['method'];w=row['weight']
                a=float(row['alpha']);p=int(row['npair']);n=int(row['nlow'])
                cost=float(row['cost']);budget=float(row['budget'])
                assert 0<cost<=budget+1.e-10
                h,l,k=retrieve(tb,t,m)
                mean=h/p if n==0 else (h+(a*a*l)-2*a*k)/p+(a**2)*l/n
                ev=next(q for q in tab if q['net']==net and int(q['stress'])==t and q['method']==m and q['weight']==w)
                np.testing.assert_allclose(mean.mean(),float(ev['variance']),atol=1.e-12)
                assert np.all(mean>0.)
                if n and w=='fit':
                    np.testing.assert_allclose(a,float(row['k'])/float(row['l'])*n/(n+p),atol=1.e-12)
                rids+=1
        with np.load(OUT/f'repeat{t}.npz') as raw:
            for m in REPEAT:
                inp=raw[m]
                x=next(r for r in load('repeat') if int(r['stress'])==t and r['method']==m)
                assert inp.shape==(NREP,7044)
                assert abs(float(x['variance'])-inp.var(0,ddof=1).sum())<1.e-11
                assert len([r for r in load('repeat_times') if int(r['stress'])==t and r['method']==m])==NREP
    # Restore each of the 96 trained networks using the cached weights and a new replay of test samples.
    tests=[sample(4096,s,bool(i),'raw') for i,s in enumerate([11920100,11920200])]
    results=load('train_mse');total=0
    for r in results:
        with np.load(OUT/("learner_%s_%s_%s.npz"%(r['tag'],r['rep'],r['method']))) as f:
            W.update(dict(f))
        if r['tag']=='wall':assert float(r['seconds'])<=3.
        else:assert int(r['steps'])==40
        for i,(x,y) in enumerate(tests):
            s=0.
            for ix in np.array_split(np.arange(len(x)),16):
                d,g,a,_=model(x[ix]);u,v,w=(y[ix]*a).transpose(2,0,1)
                s+=np.sum(1+abs(d)**2+abs(g)**2+2*(d.conj()*(g*u-v)-g.conj()*w).real)
            assert abs(s/(4*len(x))-float(r['mse'+str(i)]))<1.e-11
            total+=1
    assert total==192
    select('old')
    val=dict(rows=rids,replayed_scores=total,repeated_gradient_vectors=2*len(REPEAT)*NREP,all_seven_timing_rounds_s=costtime,
         seconds_main_timing_only=sum(float(r['seconds']) for r in load('times') if (r['h'],r['l']) in [('step',''),('step','avg'),('','avg')]),
         main_pilot_forward_backward_lower_estimate_s=2048*prices0['step','avg'])
    (OUT/'audit.json').write_text(json.dumps(val,indent=2))
    print(val)
if __name__=='__main__':audit()
