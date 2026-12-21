"""Recompute all contrasts from record-level scores, NumPy and SciPy only."""
from rotorx_core import *
from scipy.stats import t as student
from functools import lru_cache
MAIN='half'
CONTROL=('shared_proj','jointgru','selection','wide_cv_clip','canon','harmonic','edges',
         'split','reverse','frozen','spectral0','stack')
LOCAL=('canon','harmonic','edges','split','reverse','frozen','stack')
SETS={'rotor':('rotor','source',CONTROL),'music':('sol','source',CONTROL),'local':('rotor','local',LOCAL)}
for _name in ('tail','short'):
    SETS[_name]=(_name,'source',CONTROL)
    SETS[_name+'_local']=(_name,'local',LOCAL)
def signed_sums(x):
    a=np.zeros(1)
    for v in x:a=np.concatenate([a-v,a+v])
    return a
def exact(d):
    if not np.isfinite(d).all():raise ArithmeticError
    scale=np.max(abs(d))
    if scale==0:return 1.
    d=d/scale
    thr=abs(np.sum(d))-1.e-11
    if thr<=0:return 1.
    i=len(d)//2
    left=signed_sums(d[:i])
    right=np.sort(signed_sums(d[i:]))
    hi=(len(right)-np.searchsorted(right,thr-left,'left')).sum()
    lo=np.searchsorted(right,-thr-left,'right').sum()
    return float((hi+lo)/2**len(d))
def holm(rows):
    order=sorted(rows,key=lambda x:x['p'])
    prev=0.
    for j,r in enumerate(order):
        r['holm']=prev=min(1.,max(prev,r['p']*(len(rows)-j)))
def unit_means(group,mat):
    g=np.unique(group)
    # The archive stores [training repeats, records, horizons].
    z=np.stack([mat[:,group==k].mean(1,dtype=float)for k in g],axis=1)
    return g,z
def confidence(d):
    mid=d.mean()
    delta=student.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return mid-delta,mid+delta
@lru_cache(None)
def axes(n,m):
    rng=np.random.default_rng(2300800000+100*n+m)
    rows=30000
    a=rng.multinomial(n,np.full(n,1./n),size=rows)/n
    b=rng.multinomial(m,np.full(m,1./m),size=rows)/m
    return a,b
def crossed(groups,d):
    if len(groups)not in (24,12):return None
    cond=np.array([x.rsplit('_',1)[0]for x in groups])
    freq=np.array([int(x.rsplit('_',1)[1])for x in groups])
    a,row=np.unique(cond,return_inverse=True)
    b,col=np.unique(freq,return_inverse=True)
    assert len(a)==6 and len(b)in (4,2)
    g=np.full((6,len(b)),np.nan)
    g[row,col]=d
    assert np.isfinite(g).all()
    return a,b,g
def boot(groups,d):
    v=crossed(groups,d)
    if v is None:
        w=axes(len(d),1)[0]
        center=w@d
        sr=sn=-1
    else:
        names,frequencies,g=v
        a,b=axes(*g.shape)
        center=np.sum((a@g)*b,axis=1)
        sr=np.sum(g.mean(0)>0.);sn=np.sum(g.mean(1)>0.)
    lo,hi=np.quantile(center,[.025,.975])
    return dict(boot_low=lo,boot_high=hi,wins_speeds=sr,wins_conditions=sn)
def report(key,main=MAIN,writeout=True):
    prefix,split,control=SETS[key]
    rows=[];summaries=[];tasks=[];cross=[];weights=[]
    for m in (2,3,4):
        tag=prefix+str(m)
        d=load(SAVE/(tag+'_'+split+'.npz'))
        assert int(d['order'])==m and str(d['split'])==split
        assert np.array_equal(d['grid'],HORIZONS[:3]if prefix=='tail'else HORIZONS)
        nrec=len(np.unique(d['records']))
        assert nrec==len(d['records'])==len(d['ids'])
        units=np.unique(d['ids'])
        assert len(units)==dict(sol=14,rotor=24,tail=24,short=12)[prefix]
        if prefix!='sol':assert nrec==50*len(units)
        stats={}
        for name,arr in d.items():
            if name.startswith('mix_'):
                y,z=unit_means(d['ids'],arr[None])
                weights.append(dict(m=m,expert=name[4:],mean=z.mean(),**dict(zip(('h1','h2','h4','h8'),z.mean((0,1))))))
            if not name.startswith('risk_'):continue
            arm=name[5:]
            g,z=unit_means(d['ids'],arr)
            e=z.mean((0,2))
            horizon=z.mean((0,1));per=z.mean((1,2))
            assert np.isfinite(z).all() and np.array_equal(g,units)
            stats[arm]=e
            summaries.append(dict(m=m,key=arm,records=nrec,units=len(g),repeats=len(z),mean=e.mean(),
                            seed_sd=per.std(ddof=1)if len(per)>1 else'',**dict(zip(('h1','h2','h4','h8'),horizon))))
            for q,v in zip(g,e):tasks.append(dict(m=m,key=arm,group=q,mean=v))
        for other in control:
            a=stats[main];b=stats[other];delta=b-a
            lo,hi=confidence(delta)
            p=exact(delta)
            rows.append(dict(m=m,key=main,other=other,mean=a.mean(),alt=b.mean(),delta=delta.mean(),
                    percent=100.*delta.mean()/b.mean(),lo=lo,hi=hi,wins=(delta>0).sum(),groups=len(delta),p=p,holm='',
                    **boot(units,delta)))
            if prefix!='sol':
                c,v,g=crossed(units,delta)
                for l,n,z in [('condition',c,g.mean(1)),('frequency',v,g.mean(0))]:
                    for x,y in zip(n,z):cross.append(dict(m=m,key=main,other=other,axis=l,level=x,delta=y))
    holm(rows)
    assert len(rows)==3*len(control)
    win=sum(r['delta']>0 and r['holm']<.05 for r in rows)
    lose=sum(r['delta']<0 and r['holm']<.05 for r in rows)
    print(key,'n',len(rows),'win',win,'loss',lose,flush=True)
    if writeout:
        for label,data0 in [('comparisons',rows),('means',summaries),('groups',tasks),('axes',cross),('mix',weights)]:
            if data0:write(key+'_'+label,data0)
    return summaries,rows
def verify_exact():
    rng=np.random.default_rng(2300996101)
    for n in (4,6,7,11,15,18):
        for x in (rng.normal(size=n),np.ones(n),rng.integers(-3,5,size=n).astype(float),np.zeros(n)):
            actual=np.mean(abs(signed_sums(x))>=abs(np.sum(x))-1.e-10)
            if exact(x)!=actual:raise ArithmeticError((n,x))
if __name__=='__main__':
    verify_exact()
    for k in sys.argv[1:]or SETS:report(k)
