"""Use only compact teacher score files to reproduce comparisons."""
from rotorx_report import *
def compute(extra=False,balanced=False):
    head='balance_'if balanced else('real_'if extra else'')
    main='pooled4'if balanced else('realGLS'if extra else'projection')
    nmethod=9 if balanced else(3 if extra else 7)
    for tag in ('old','tail','far'):
        means=[];groups=[];pairs=[]
        for m in (2,3,4):
            data=load(SAVE/f'teach_{head}{tag}_{m}.npz')
            names=list(data['methods'])
            assert len(names)==nmethod and len(np.unique(data['notes']))==1200 and int(data['m'])==m
            for n in data['sizes']:
                stats={}
                for method in names:
                    u,e=unit_means(data['ids'],data[f'{n}_{method}'])
                    assert len(u)==24 and e.shape[:2]==(3,24)
                    s=e.mean(axis=(0,2))
                    means.append(dict(m=m,n=n,teacher=method,mean=s.mean(),sd=e.mean((1,2)).std(ddof=1),
                              **{f'query{j}':z for j,z in enumerate(e.mean((0,1)))}))
                    for k,w in zip(u,s):groups.append(dict(m=m,n=n,teacher=method,group=k,mean=w))
                    stats[method]=s
                for other in names:
                    if other==main:continue
                    a=stats[main];b=stats[other]
                    delta=b-a
                    lo,hi=confidence(delta)
                    pairs.append(dict(m=m,n=n,other=other,mean=a.mean(),alt=b.mean(),delta=delta.mean(),
                                  percent=100.*delta.mean()/b.mean(),lo=lo,hi=hi,wins=(delta>0).sum(),units=len(delta),
                                  p=exact(delta),holm='',**boot(u,delta)))
        holm(pairs)
        assert len(pairs)==(nmethod-1)*6
        for label,rows in [('means',means),('groups',groups),('comparisons',pairs)]:
            write(f'teacher_{head}{tag}_{label}',rows)
        print(tag,'wins',sum(r['delta']>0 and r['holm']<.05 for r in pairs),
                  'loss',sum(r['delta']<0 and r['holm']<.05 for r in pairs),flush=True)
if __name__=='__main__':compute('real'in sys.argv,'balance'in sys.argv)
