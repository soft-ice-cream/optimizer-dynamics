"""Paired risk and training variance. Every replicate uses its own test batch."""
from gram_study import *
from duo_report import contrast
from paired_stats import adjust

def decode(i,u):
    z=load(path(i,u))
    K,m,la=CASES[i]
    assert int(z['s'])==seed(i,u) and int(z['i'])==i and list(z['names'])==MODEL_NAMES
    b=la/np.sqrt(K)
    rows=[];dbg=[]
    for p in (1,5):
        M=z[f'm{p}'];B=z[f'b{p}']
        assert np.min(np.linalg.eigvalsh(M[:2]))>0.
        for n in LEVELS:
            t=f'{p}_{n}'
            w=z['w'+t]
            v=z['debug'+t];coef=z['weight'+t]
            ans=np.einsum('djp,qp->qdj',w,2.*B)-np.einsum('djp,qpl,djl->qdj',w,M,w)
            q=ans.mean(1)
            dw=w[0]-w[1]
            vs=.5*((dw@M[0])*dw).sum(1)
            tag=dict(i=i,K=K,m=m,la=la,p=p,n=n,u=u)
            dbg.append(dict(**tag,quad=z['quad'],**{f'coef{j}':a for j,a in enumerate(coef.mean((0,1)))},
                              neg=(coef<0.).mean(),peak=abs(coef).max()))
            for j,k in enumerate(MODEL_NAMES):
                rows.append(dict(**tag,key=k,reject=int(v[:,j,0].sum()),level=np.min(v[:,j,1]),
                       gain=q[0,j],gain_true=b*b*q[0,j],tangent=q[1,j],control=q[2,j],
                       variance=vs[j],variance_true=b*b*vs[j],penalty=vs[j]*n,coef_max=abs(w[:,j]).max()))
    return rows,dbg
def aggregate(rows):
    means=[];pairs=[]
    idx={}
    for x in rows:
        idx.setdefault((x['i'],x['p'],x['n'],x['key']),[]).append(x)
    for i,(K,m,la)in enumerate(CASES):
        b2=la**2/K
        for p in (1,5):
            for n in LEVELS:
                bag={}
                tag=dict(i=i,K=K,m=m,la=la,width=p,n=n)
                for key in MODEL_NAMES:
                    v=idx[(i,p,n,key)]
                    assert [x['u']for x in v]==list(range(REPS))
                    out=dict(**tag,key=key,floored=sum(x['reject']for x in v),peak=max(x['coef_max']for x in v))
                    bag[key]={}
                    for k in ('gain','gain_true','tangent','control','variance','variance_true','penalty'):
                        a=np.array([x[k] for x in v])
                        avg,lo,hi=ci(a)
                        out.update({k:avg,k+'_lo':lo,k+'_hi':hi})
                        bag[key][k]=a
                    means.append(out)
                for key in MODEL_NAMES:
                    if key==MAIN:continue
                    for metric,sgn in (('gain',1.),('variance',-1.)):
                        if metric=='variance' and key in ('analytic','raw_prior','zero'):continue
                        x=bag[MAIN];y=bag[key]
                        d=sgn*(x[metric]-y[metric])
                        primary=(key in REFERENCES and p==5 and n==TOTAL)
                        if primary:
                            w=contrast(d)
                        else:
                            avg,lo,hi=ci(d)
                            w=dict(delta=avg,lo=lo,hi=hi,plus=int((d>0.).sum()),nz=int((d!=0.).sum()),
                                p='',sign='',holm='',holm_sign='')
                        pairs.append(dict(**tag,key=MAIN,other=key,metric=metric,primary=int(primary),**w,
                            median=np.median(d),raw=w['delta']*b2,raw_lo=w['lo']*b2,raw_hi=w['hi']*b2,
                            alt=np.mean(x['tangent']-y['tangent']),check=np.mean(x['control']-y['control']),
                            relvar=x['variance'].mean()/y['variance'].mean()if y['variance'].mean()>1.e-14 else ''))
    return means,pairs
def report():
    runs=[];debug=[]
    for i in range(len(CASES)):
        for u in range(REPS):
            r,z=decode(i,u)
            runs.extend(r);debug.extend(z)
        print(i,len(runs),flush=True)
    means,pairs=aggregate(runs)
    totals=[]
    for metric,count in [('gain',220),('variance',198)]:
        v=[x for x in pairs if x['metric']==metric and x['primary']]
        assert len(v)==count
        for key,field in (('p','holm'),('sign','holm_sign')):
            w=[dict(x,p=x[key])for x in v]
            assert adjust(w)==count
            for a,b in zip(v,w):a[field]=b['holm']
            for k in ['all',*REFERENCES]:
                x=v if k=='all'else[y for y in v if y['other']==k]
                if not x:continue
                def direction(row):
                    return row['delta'] if field=='holm' else 2*row['plus']-row['nz']
                plus,minus=[sum(z[field]<.05 and direction(z)*s>0. for z in x) for s in(1,-1)]
                totals.append(dict(metric=metric,stat=field,other=k,n=len(x),positive=plus,negative=minus,
                        unclear=len(x)-plus-minus))
                if k=='all' or field=='holm':print(metric,field,k,plus,minus,len(x)-plus-minus,flush=True)
    for name,t in [('runs',runs),('debug',debug),('means',means),('pairs',pairs),('totals',totals)]:save('gram_'+name,t)
if __name__=='__main__':report()
