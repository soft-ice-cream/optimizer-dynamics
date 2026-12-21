"""Repeat the full test with saved weights and adaptive positive-quadrant quadrature.

No changed predictions or thresholds for the learning algorithm. Original values
are retained. The revision concerns integration, including the reference posterior.
"""
from markov_adaptive import *
from markov_study import scorepath as original
def revised(n,r,T):return ROOT/'markov_revised'/f'eval_{n}_{r:02d}_{T}.npz'
def grid(x,t,level=0):
    c,s=locate(x)
    sharp=max(c)>10. or max(c/s)>150.
    if level==0:
        par=(15,6,.95,9.) if sharp else (10,3,1.,8.)
    else:par=(19,8,.87,10.)if sharp else (14,5,.81,9.)
    return settings(x,t,(c,s),*par),sharp

def evaluate_set(d,b,sharp,check=False):
    out={'actual':measure(d,d['raw']),'reference':measure(d,d['alt'])}
    mask=[]
    for k,m in b.items():
        a=one(d,m,refine_grid=False)[0]
        threshold=.20 if not sharp else .025
        added=(a['tv']>threshold or a['kl']>.15 or abs(a['excess'])>2.5)
        if added:
            if check:opt=(22,8,10.,.82)
            elif sharp:opt=(18,7,9.,1.)
            else:opt=(13,5,9.,1.)
            a=one(d,m,True,*opt[:3],force=True,span=opt[3])[0]
        out[k]=a;mask.append(int(added))
    return out,mask
def study(n,r):
    b=weights(n,r)
    s=seed(n,r);start=time.perf_counter()
    for T in LENGTHS:
        if revised(n,r,T).exists():continue
        t,x=sample(s+10000+T,TEST,T)
        old=load(original(n,r,T))
        assert np.array_equal(t,old['t'])
        keys=list(old['keys']);fld=list(old['fields'])
        tv=old['values'][:,:,fld.index('tv')]
        # Recheck common points and the largest pre-revision N discrepancy.
        checks={0,1,int(np.argmax(tv[:,keys.index('N')]))}
        rows=[];err=[];flags=[];sizes=[];ctr=[]
        for i in range(TEST):
            d,sharp=grid(x[i],t[i])
            z,f=evaluate_set(d,b,sharp)
            flags.append(f);sizes.append(len(d['t']));ctr.append([d['center'],d['width']])
            if i in checks:
                g,_=grid(x[i],t[i],1)
                v,_=evaluate_set(g,b,sharp,True)
                for k in v:
                    err.append(dict(n=n,r=r,T=T,key=k,i=i,**{h:abs(v[k][h]-z[k][h]) for h in z[k]}))
            rows.append(z)
        q=summary(rows)
        assert list(q['keys'])==keys and list(q['fields'])==fld
        assert np.isfinite(q['values']).all()
        delta=abs(q['values']-old['values']).max((0,1))
        save(f'markov_refined_num_{n}_{r:02d}_{T}',err)
        dump(revised(n,r,T),dict(seed=s+10000+T,t=t,**q,flags=flags,sizes=sizes,center=ctr))
        print(n,r,T,round(time.perf_counter()-start,1),np.median(sizes),sum(map(sum,flags)),delta[fld.index('tv')],flush=True)
def run(worker,total):
    for i,(n,r)in enumerate(CASES):
        if i%total==worker:study(n,r)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
