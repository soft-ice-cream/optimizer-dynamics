"""Aggregate at the independently trained model, retaining all held-out cases."""
from markov_study import *
from scipy.stats import binomtest

def contrast(x):
    d,lo,hi=ci(x)
    v=x.std(ddof=1)
    w=int((x>0.).sum());l=int((x<0.).sum())
    t=2.*student.sf(abs(d)*np.sqrt(len(x))/v,len(x)-1) if v else float(d==0.)
    sign=binomtest(w,w+l).pvalue if w+l else 1.
    return dict(delta=d,lo=lo,hi=hi,wins=w,losses=l,p=t,sign=sign)
def adjust(v):
    for metric,key in (('p','holm'),('sign','holm_sign')):
        z=0.
        for j,r in enumerate(sorted(v,key=lambda a:a[metric])):
            z=max(z,min(1.,(len(v)-j)*r[metric]))
            r[key]=z
    for r in v:
        r['result']=int(np.sign(r['delta']))if r['holm']<.05 else 0
        r['result_sign']=int(np.sign(r['wins']-r['losses']))if r['holm_sign']<.05 else 0

def results(refined=False):
    path=scorepath
    tag='markov_'
    if refined:
        from markov_rescore import revised as path
        tag='markov_refined_'
    checks=[];raw=[];means=[];times=[];pairs=[];bounds=[]
    keys=None;seeds=set()
    for n in BUDGET:
        for r in range(R):
            times.extend(table(f'markov_fit_{n}_{r:02d}'))
        for T in LENGTHS:
            store=[];allnum=[]
            for r in range(R):
                d=load(path(n,r,T))
                assert int(d['seed'])==seed(n,r)+10000+T and int(d['seed'])not in seeds
                seeds.add(int(d['seed']))
                if keys is None:keys=list(d['keys']);fields=list(d['fields'])
                assert list(d['keys'])==keys and list(d['fields'])==fields
                v=d['values']
                assert v.shape==(TEST,len(keys),len(fields)) and np.isfinite(v).all()
                assert np.all(v[:,:,fields.index('tv')]<=1.+1.e-10)
                assert abs(.5+.5*v[:,:,fields.index('tv')]-v[:,:,fields.index('ideal')]).max()<1.e-14
                for j,k in enumerate(keys):
                    raw.append(dict(n=n,r=r,T=T,key=k,**dict(zip(fields,v[:,j,:].mean(0)))))
                store.append(v)
                allnum.extend(table(tag+f'num_{n}_{r:02d}_{T}'))
                bounds.extend(table(f'markov_bound_{n}_{r:02d}_{T}'))
            data=np.stack(store)
            tv=data[:,:,:,fields.index('tv')]
            for j,k in enumerate(keys):
                mid=data[:,:,j].mean(1)
                out=dict(n=n,T=T,key=k,**dict(zip(fields,mid.mean(0))))
                vv=tv[:,:,j]
                d=ci(vv.mean(1))
                out.update(lo=d[1],hi=d[2],sd=vv.mean(1).std(ddof=1),median=np.median(vv),
                    q95=np.quantile(vv,.95),maximum=vv.max(),worst_fit=vv.mean(1).max())
                means.append(out)
                q=[u for u in allnum if u['key']==k]
                checks.append(dict(n=n,T=T,key=k,records=len(q),**{s:max(float(b[s])for b in q)for s in fields}))
            for a,b in COMPS:
                e=(tv[:,:,keys.index(b)]-tv[:,:,keys.index(a)]).mean(1)
                pairs.append(dict(n=n,T=T,first=a,second=b,**contrast(e)))
    assert len(pairs)==48
    adjust(pairs)
    for k,v in [('means',means),('runs',raw),('comparison',pairs),('numerics',checks),('population',bounds),('training',times)]:
        save(tag+k,v)
    for a,b in COMPS:
        q=[r for r in pairs if r['first']==a and r['second']==b]
        print(a,b,[r['result']for r in q],[r['result_sign']for r in q])
    print('n,T',[(n,T)for n in BUDGET for T in LENGTHS])
    for k in keys:
        q=[a for a in means if a['key']==k]
        print(k,*['%.4g'%a['tv']for a in q],'max delta',max(a['tv']for a in checks if a['key']==k))
if __name__=='__main__':results('refined' in sys.argv[1:])
