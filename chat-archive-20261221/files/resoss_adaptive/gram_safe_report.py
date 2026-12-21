"""All comparisons are paired at the independently regenerated training-set level."""
from gram_safe_study import *
from duo_report import contrast
from paired_stats import adjust
def report():
    runs=[];means=[];pairs=[]
    for i,(K,m,la) in enumerate(CASES):
        ulist=[]
        for u in range(REPS):
            v=load(path(i,u))
            assert list(v['names'])==list(KEYS) and int(v['seed'])==seed(i,u)
            vals=v['measures']
            assert np.max(vals[...,0]-vals[...,1])<1.e-13
            ulist.append(vals)
            for l,n in enumerate(SIZES):
                for j,k in enumerate(KEYS):
                    val=vals[l,j]
                    runs.append(dict(i=i,u=u,K=K,m=m,la=la,n=n,key=k,gain=val[0],clip=val[1],
                          outside=val[2],maximum=abs(v['w'][l,j]).max(),**dict(zip(v['stats'],v['a'][l,j]))))
        vals=np.stack(ulist)
        for l,n in enumerate(SIZES):
            for j,k in enumerate(KEYS):
                x=vals[:,l,j]
                z=[a for a in runs if a['i']==i and a['n']==n and a['key']==k]
                assert len(z)==REPS
                avg=x.mean(0)
                tag=dict(i=i,K=K,m=m,la=la,n=n)
                means.append(dict(**tag,key=k,gain=avg[0],clip=avg[1],outside=avg[2],
                   riskneg=int((x[:,0]<0).sum()),clipneg=int((x[:,1]<0).sum()),
                   hits=sum(a['hit']for a in z),rho=np.mean([a['rho']for a in z]),
                   back=sum(a['rho']==0 for a in z),worst=x[:,0].min(),worstclip=x[:,1].min()))
                if k not in REF:continue
                for q,metric in enumerate(('gain','clip')):
                    d=vals[:,l,0,q]-x[:,q]
                    # The zero branch returns the same v0 to bit accuracy.
                    r=contrast(d)
                    pairs.append(dict(**tag,key='safe',other=k,metric=metric,primary=1,**r,
                              worst=d.min(),best=d.max(),median=np.median(d)))
    summary=[]
    for metric in ('gain','clip'):
        v=[a for a in pairs if a['metric']==metric]
        assert len(v)==180
        for p,k in [('p','holm'),('sign','holm_sign')]:
            c=[dict(x,p=x[p])for x in v]
            assert adjust(c)==180
            for a,b in zip(v,c):a[k]=b['holm']
            effect=lambda z:z['delta']if k=='holm'else 2*z['plus']-z['nz']
            for other in ['all',*REF]:
                z=[x for x in v if other=='all'or x['other']==other]
                pos,neg=[sum(x[k]<.05 and effect(x)*r>0. for x in z)for r in (1,-1)]
                print(metric,k,other,pos,neg,len(z)-pos-neg)
                summary.append(dict(metric=metric,stat=k,other=other,positive=pos,negative=neg,
                      unresolved=len(z)-pos-neg))
    for k,data in [('runs',runs),('means',means),('comparison',pairs),('totals',summary)]:
        save('gram_safe_'+k,data)
if __name__=='__main__':report()
