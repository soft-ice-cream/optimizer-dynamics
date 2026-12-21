"""Execute the actual planned batch-gradient estimators, in shuffled order, with new samples."""
from experiment import *
NREP=40
REPEAT=('step','orbit','anti','avg','d3','d8','true','mc8_match')
def part(n,seed,stress,h,m,alpha):
    blocks=max(1,int(n/SIZE+.5))
    assert blocks<=6
    total=0.
    for j in range(blocks):
        size=(j+1)*n//blocks-j*n//blocks
        total=total+(size/n)*batch(size,seed+j*7,stress,h,m,alpha)
    return total
def execute(r,seed,stress,sfactor=1.):
    m=r['method']
    n=int(int(r['nlow'])*sfactor+.5)
    p=int(int(r['npair'])*sfactor+.5)
    a=float(r['alpha'])
    if not n:return part(p,seed,stress,m,None,0.)
    return part(p,seed,stress,'step',m,a)+a*part(n,seed+50,stress,None,m,0.)
def getplan(tr):
    return {r['method']:r for r in load('plan') if int(r['stress'])==tr and r['weight']!='unit'}
def stats(z,t,nboot=3000):
    post=[]
    def boot(x):
        # Bootstrap the whole set of independent repeated gradients, keeping methods paired.
        x=x-x.mean(0);g=x@x.T
        den=NREP-1
        return ((idx@np.diag(g))-((idx@g)*idx).sum(1)/NREP)/den
    idx=np.random.default_rng(5155502).multinomial(NREP,np.ones(NREP)/NREP,nboot)
    base='step'
    def var(m):return z[m].var(0,ddof=1).sum()
    denom=boot(z[base])*np.median(t[base])
    for m in z:
        c=np.median(t[m]);value=var(m)
        b=boot(z[m])*c/denom
        lo,hi=np.quantile(b,[.025,.975])
        post.append(dict(method=m,repeats=NREP,median=c,mean=np.mean(t[m]),variance=value,
               variance_ratio=value/var(base),ratio=value*c/(var(base)*np.median(t[base])),
               lo=lo,hi=hi,mean_cost_ratio=value*np.mean(t[m])/(var(base)*np.mean(t[base]))))
    return post
def run():
    select('old')
    output=[];dur=[]
    rng=np.random.default_rng(10715)
    for tr in (0,1):
        plan=getplan(tr)
        timings={m:[] for m in REPEAT}
        res={m:[] for m in REPEAT}
        for i in range(-1,NREP):
            seed=9710000+10000*tr+100*i
            for order,m in enumerate(rng.permutation(REPEAT)):
                t0=time.perf_counter()
                g=execute(plan[m],seed,bool(tr))
                secs=time.perf_counter()-t0
                assert g.shape==(7044,) and np.isfinite(g).all()
                if i>=0:
                    dur.append(dict(stress=tr,rep=i,seed=seed,order=order,method=m,seconds=secs))
                    timings[m].append(secs)
                    res[m].append(g)
            if i%5==4:print('repeat',tr,i,flush=True)
        z={m:np.array(v) for m,v in res.items()}
        np.savez_compressed(OUT/('repeat%d.npz'%tr),**z)
        output.extend([dict(stress=tr,**r) for r in stats(z,timings)])
        save('repeat_times',dur);save('repeat',output)
if __name__=='__main__':run()
