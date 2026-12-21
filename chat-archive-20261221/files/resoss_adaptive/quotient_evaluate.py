"""Development-only comparison of different hidden-phase corrections."""
from quotient_mle import *
def scorecards(keys,raw,end):
    L=guarded(raw,end)
    rows=[]
    for k,v in enumerate(keys):
        x=L[:,:,k].mean(1)-L[:,:,0].mean(1)
        y=raw[:,:,k].mean(1)-raw[:,:,0].mean(1)
        rows.append(dict(key=v,gain=x.mean(),se=x.std(ddof=1)/np.sqrt(len(x)),raw=y.mean(),
                    rawse=y.std(ddof=1)/np.sqrt(len(y)),score=L[:,:,k].mean(),worst=x.min(),best=x.max()))
    return rows
def run(worker,total,count=2048):
    tic=time.perf_counter();rows=[]
    for j,(m,i)in enumerate(protocols()):
        if j%total!=worker:continue
        a=load(file(m,i))
        b={k:v[:count]for k,v in a['test'].items()};d=design(m,i)
        w=load(mlefile(m,i))
        pred=dict(anchor=np.zeros_like(b['raw']))
        for k,x in w.items():
            pred['MLE_'+k]=decision(b,x)
            if k.endswith('_plain'):pred['MLE_half_'+k]=decision(b,dict(x,shrink=.35))
        keys,raw,_=score(b,d,pred,mesh(d),9.,base=False)
        tab=scorecards(keys,raw,b['end'])
        rows.extend(dict(m=m,i=i,n=count,**v)for v in tab)
        save(f'quotient_eval_{worker}',rows)
        print(m,i,round(time.perf_counter()-tic,2),*['%.4g'%max(v['gain'] for v in tab if v['key'].endswith('_'+k))for k in OPTS],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
