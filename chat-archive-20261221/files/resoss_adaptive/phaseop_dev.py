"""Development scores, measured on realized endpoints, with and without a guard."""
from phaseop_likelihood import *
def guarded(score,end,eps=1.e-4):
    # A normalized t_4 reference on R^4, separately for each realized endpoint.
    h=np.log(6.)-2.*np.log(4.*np.pi)-4.*np.log1p(.25*inner(end,end))
    return np.logaddexp(np.log1p(-eps)+score,np.log(eps)+h[...,None])
def predictors(a,b,m,i):
    w=load(weights(m,i))
    pred={'anchor':b['full']*0.,'thermal':None,'harmonic':None}
    for j in ('full','raw','micro','microphase','mixed','heat_full'):
        pred[j+'_N']=evaluate(b['feature'],w['N480_'+j])
    pred['small_N']=evaluate(b['feature'],w['N80_microphase'])
    pred['raw_shrink']=.15*evaluate(b['feature'],w['N80_raw'])
    r=simple(a,b,8192,['micro','microphase','full','raw'],.03)
    pred.update({k+'_R':v for k,v in r.items()})
    return pred
def mesh(d):
    s=clock_std(d)*d.m/(np.sqrt(d.tau)*d.heat)
    return max(1280,256*int(np.ceil(s))) if s else 1
def run(worker,total,lim=2048,first=0,last=100):
    rows=[];tic=time.perf_counter()
    cases=[(m,i)for i in (2,6,11,0,1,15,7,10,12,13,14,3,4,5,8,9)for m in (2,3,1)if file(m,i).exists()]
    for j,(m,i)in enumerate(cases):
        if j%total!=worker or j<first or j>=last:continue
        if not weights(m,i).exists():raise ValueError(('missing',m,i))
        h=load(file(m,i))
        a=h['train'];b={k:v[:lim]for k,v in h['test'].items()}
        d=design(m,i)
        p=predictors(a,b,m,i)
        n=mesh(d)
        keys,U,C=score(b,d,p,n,9.)
        L=guarded(U,b['end'])
        # Check a subset and the most difficult observation.
        ix=np.unique(np.r_[np.arange(64),U.min((1,2)).argmin(),U[:,:,0].min(1).argmin()])
        _,V,_=score({k:v[ix]for k,v in b.items()},d,{k:v[ix]if v is not None else None for k,v in p.items()},2*n,11.)
        err=abs(guarded(V,b['end'][ix])-L[ix]).max((0,1))
        r=[]
        for k,w in enumerate(keys):
            ll=L[:,:,k].mean(1)
            x=ll-L[:,:,0].mean(1)
            r.append(dict(m=m,i=i,key=w,size=n,score=ll.mean(),gain=x.mean(),std=x.std(ddof=1)/np.sqrt(len(x)),
               raw=U[:,:,k].mean(),raw_gain=(U[:,:,k]-U[:,:,0]).mean(),worst=x.min(),cv=x.max(),clip=C[:,k].mean(),
               below=(U[:,:,k]<-12.).mean(),numerical=err[k],n=len(x),reps=U.shape[1]))
        rows.extend(r)
        save(f'phaseop_dev_{worker}',rows)
        print(m,i,n,round(time.perf_counter()-tic,2),*[round(q['gain'],5) for q in r if q['key']in ('full_N','raw_N','micro_N','microphase_N','microphase_R','det')],'err %.3g'%err.max(),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
