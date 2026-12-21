"""Preliminary costs and physical stratum tests. Fixed old weight and new independent seeds."""
from systems import *
from allocation import estimate
from functools import lru_cache
CAND=('avg','undamped','band','wrong','strang','strangband','d3','d8','band3','none')
def prices():
    net.select('old')
    log=[];g=np.random.default_rng(81538)
    methods=[(mode,False,None,512) for mode in CAND]
    methods+=[('avg',True,r,512) for r in (None,3,4)]
    methods+=[('avg',True,r,128) for r in (None,3,4)]
    methods+=[('avg',False,None,128),('step',False,None,512)]
    for i in range(10):
        tag=['std','stress','long','short'][i%4]
        seed=15900000+i*50
        for j in g.permutation(len(methods)):
            mode,b,sector,n=methods[j]
            t0=time.perf_counter()
            if mode=='step':
                eps,s=CASES[tag];q=net.batch(n,seed,s,'step',None,eps=eps)
            else:q=get_mean(n,seed,tag,mode,sector,b)
            cost=time.perf_counter()-t0
            assert np.isfinite(q).all()
            if i:log.append(dict(rep=i,method=mode,paired=int(b),sector=sector or 0,n=n,seconds=cost,unit=cost/n))
    save('prices',log)
    price.cache_clear()
@lru_cache(None)
def price(mode='avg',paired=False,sector=0,n=512):
    return float(np.median([float(r['unit']) for r in table('prices') if r['method']==mode and
       int(r['paired'])==int(paired) and int(r['sector'])==sector and int(r['n'])==n]))
def compare():
    out=[]
    for tag in ['std','long']:
        eps,stress=CASES[tag]
        for sector in (3,4):
            obs={m:[] for m in CAND}
            for i in range(24):
                seed=15800000+int(tag=='long')*10000+3000*sector+i*50
                n=512
                p=params(n,seed,stress,sector)
                e=noise(p,seed+2,12)
                x,rec=high(p,seed+1,eps,H,True)
                y=future(p,x[:,-1],seed,eps,'step')
                g=net.gradient((x+e,y))
                wr=couple(p,rec,eps)
                for mode in CAND:
                    s,m=coarse(p,wr,eps,mode)
                    obs[mode].append(g-net.gradient((s+e,m)))
            for mode in CAND:
                d=np.stack(obs[mode])
                loo=np.array([u2(np.delete(d,k,0)) for k in range(len(d))])
                out.append(dict(case=tag,sector=sector,mode=mode,bias=u2(d),se=np.sqrt((len(d)-1)*loo.var()),
                    paired_var=n*d.var(0,ddof=1).sum(),price=price(mode)))
            print(tag,sector,'done',flush=True)
            save('mechanism',out)
if __name__=='__main__':prices();compare()
