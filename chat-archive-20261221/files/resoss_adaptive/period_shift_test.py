"""Independent frozen-gradient comparison of six physically unbiased labels."""
from period_shift import *
from period_variance import tensor,channels
from paired_stats import adjust
from scipy.stats import binomtest,ttest_1samp
import period_global_second as pg
R=16
KEYS=['path','hybrid','global','local','shift','lagged']
DIR=ROOT/'shift_gradient'
def file(m,K,u):return DIR/f'{m}_{K}_{u}.npz'
def measured(d,m):
    y,s,_=physical(d,m)
    base=pg.from_observations(d,m,y)
    h=s[:,5]
    w=np.stack([s[:,0],h,base,combine(h,*block_parts(d,m)),
        combine(base,*global_parts(d,m,y)),combine(base,*global_parts(d,m,y,z=lagged(d,y)))],axis=1)
    return y,w,mask(d),effective(d,m)
def one(m,K,u):
    seed=1490000000+1000000*m+10000*K+100*u
    n=4096 if K==12 else 1024
    vec=[measured(draws(256,K,m,seed+j),m)for j in range(n//256)]
    y,s,c,e=(np.concatenate(q)for q in zip(*vec))
    assert np.isfinite(s).all()
    W=np.random.default_rng(1411005000).standard_normal((channels(y,m).shape[1],48))*.15
    a=tensor(y,m,W)
    vals=dict(seed=seed,u=u,m=m,K=K,keys=np.array(KEYS),eff=e.mean(0))
    for h in (-1,0,1):
        z=c==h if h>=0 else np.ones(n,bool)
        f=a[z];r=s[z]
        pref=f'v{h}_'
        ct=len(f)
        assert ct>2
        g=np.einsum('nr,nkj->kjr',f,r)
        ns=np.einsum('n,nkj->kj',inner(f,f),r*r)
        vals.update({pref+k:v for k,v in dict(n=ct,sums=r.sum(0),sq=(r*r).sum(0),g=g,g2=ns,
              peak=abs(r).max(0),gradraw=np.einsum('n,nkj->kj',inner(f,f),r*r[:,0:1])).items()})
    tmp=file(m,K,u).with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**vals)
    tmp.replace(file(m,K,u))
def split(m,K,u):
    rows=[]
    with np.load(file(m,K,u),allow_pickle=False)as w:
        assert (w['keys']==KEYS).all() and int(w['u'])==u
        for h in (-1,0,1):
            def f(k):return w[f'v{h}_'+k]
            n=int(f('n'))
            sg=f('g')
            g2=f('g2');sums=f('sums')
            v=(g2-inner(sg,sg)/n)/(n-1)
            q=(f('sq')-sums*sums/n)/(n-1)
            cov=(f('gradraw')-inner(sg,sg[:1])/n)/(n-1)
            d=sg-sg[:1];d2=g2+g2[:1]-2*f('gradraw')
            est=(inner(d,d)-d2)/(n*(n-1))
            for j in (0,1):
                for i,k in enumerate(KEYS):
                    rows.append(dict(m=m,K=K,rep=u,seed=int(w['seed']),shared=h,key=k,order=j+1,n=n,
                        mean=sums[i,j]/n,variance=q[i,j],gradient=v[i,j],peak=f('peak')[i,j],
                        cov=cov[i,j],mean_change_sq=est[i,j]))
    return rows
def ratio(a,b):
    z=a.sum()/b.sum()
    jack=(a.sum()-a)/(b.sum()-b)
    h=jack.std(ddof=0)*np.sqrt(R-1)*student.ppf(.975,R-1)
    return z,z-h,z+h
def summary():
    rows=[];out=[]
    for m in (1,2,3):
        for K in (12,48):
            raw=sum([split(m,K,u)for u in range(R)],[])
            rows.extend(raw)
            for h in (-1,0,1):
                for j in (1,2):
                    run=[r for r in raw if r['shared']==h and r['order']==j]
                    def get(key,col):
                        x=np.array([v[col]for v in run if v['key']==key])
                        assert len(x)==R
                        return x
                    for k in KEYS[1:]:
                        for ref in (['path','global']if k in ('shift','lagged')else['path']):
                            a=get(k,'gradient');b=get(ref,'gradient')
                            z,l,r=ratio(a,b)
                            v,vl,vr=ratio(get(k,'variance'),get(ref,'variance'))
                            d,dl,dr=ci(a-b)
                            win=int(np.sum(a<b))
                            out.append(dict(m=m,K=K,order=j,shared=h,key=k,other=ref,mean=a.mean(),reference=b.mean(),
                              label_ratio=v,label_lo=vl,label_hi=vr,ratio=z,low=l,high=r,
                              delta=d,delta_low=dl,delta_high=dr,wins=win,sign=binomtest(win,R).pvalue,
                              p=ttest_1samp(a-b,0.).pvalue,primary=int(K==12 and h==-1 and k=='shift'),holm=''))
    assert adjust(out)==12
    save('period_shift_replicates',rows)
    save('period_shift_comparison',out)
    for r in out:
        if r['primary']:print(r['m'],r['order'],r['other'],round(r['ratio'],5),r['wins'],round(r['holm'],6))
def run():
    DIR.mkdir(exist_ok=True)
    for K in (12,48):
        for m in (1,2,3):
            start=time.perf_counter()
            for u in range(R):
                if not file(m,K,u).exists():one(m,K,u)
            print(m,K,'elapsed',round(time.perf_counter()-start,2),flush=True)
    summary()
if __name__=='__main__':run()
