"""Evidence for readout risks. No method or width chosen using this report."""
from readrisk_fit import *
from duo_report import contrast
from paired_stats import adjust
def report():
    limits=table('readrisk_limits')
    runs=table('readrisk_runs')
    assert len(runs)==len(DESIGN)*REPS*len(LEVELS)*len(P)*len(ALL)
    out=[];pairs=[];num=[]
    for i,(K,m,la)in enumerate(DESIGN):
        data=[r for r in runs if int(r['i'])==i]
        for p in P:
            pred=next(r for r in limits if int(r['m'])==m and int(r['p'])==p)
            for n in LEVELS:
                group=dict(i=i,K=K,m=m,la=la,p=p,n=n)
                for k in ALL:
                    rows=[r for r in data if int(r['n'])==n and int(r['p'])==p and r['key']==k]
                    assert [int(r['u'])for r in rows]==list(range(REPS))
                    get=lambda s:np.asarray([float(r[s])for r in rows])
                    val=float(pred.get(k,0.))
                    a=dict(**group,key=k,reject=int(get('reject').sum()),min_emp=get('eigen').min(),pred=val)
                    for field in ('raw','delta','gain','versus_asym','alt','leading','secondary',
                              'leading_low','leading_bound','energy'):
                        mid,lo,hi=ci(get(field))
                        a.update({field:mid,field+'_lo':lo,field+'_hi':hi})
                    a['ratio']=a['leading']/val if val else ''
                    out.append(a)
                    if n==1024 and k in MAIN:
                        z=contrast(get('delta'))
                        for stat in ('delta','lo','hi'):z[stat]*=la**2/K
                        pairs.append(dict(i=i,m=m,K=K,la=la,width=p,n=n,key=k,primary=1,**z,
                                         normalized=a['delta'],check=a['alt'],
                                         ratio=a['ratio'],pred=val))
    assert adjust(pairs)==144
    sign=[dict(a,p=a['sign'])for a in pairs]
    assert adjust(sign)==144
    for x,y in zip(pairs,sign):x['holm_sign']=y['holm']
    for test in ('holm','holm_sign'):
        for key in ('all',*MAIN):
            r=[x for x in pairs if key=='all'or x['key']==key]
            a,b=[sum(x[test]<.05 and x['delta']*s>0. for x in r)for s in (1,-1)]
            print(test,key,len(r),a,b,len(r)-a-b)
            num.append(dict(test=test,key=key,total=len(r),positive=a,negative=b,unresolved=len(r)-a-b))
    assert len(out)==len(DESIGN)*len(P)*len(LEVELS)*len(ALL)
    print('reject',sum(x['reject'] for x in out))
    save('readrisk_means',out)
    save('readrisk_main',pairs)
    save('readrisk_totals',num)
if __name__=='__main__':report()
