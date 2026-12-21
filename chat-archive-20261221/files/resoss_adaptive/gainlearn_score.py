"""Evaluate retained study predictions without teacher or hidden conditions."""
from gainlearn_fit import *
from gainlocal_integral import posterior
from duo_net import metrics
def score(q,models):
    t=q['t']
    values={k[4:]:x for k,x in q.items()if k.startswith('ref_')}
    for k,c in models.items():
        a=output(q,c)
        values[k]=posterior(q['z'],t,a)[:,:4]
    return values
def pilot(worker,total):
    for m in (1,2,3):
        for u in range(4):
            if (m-1+3*u)%total!=worker:continue
            dest=f'gainlearn_dev_{m}_{u}'
            if not outputfile(m,u).exists()or (ROOT/(dest+'.csv')).exists():continue
            start=time.perf_counter()
            d=load(devfile(m,u));q=d['test']
            z=score(q,load(outputfile(m,u)))
            ref=z['prior']
            out=[]
            for k,x in z.items():
                mid=x[:,0]-ref[:,0]
                row=dict(m=m,u=u,key=k,**metrics(x,q['t']),diff=mid.mean(),se=mid.std()/np.sqrt(len(mid)))
                out.append(row)
            save(dest,out)
            print(m,u,len(out),round(time.perf_counter()-start,2),flush=True)
def summary():
    items=[]
    for m in (1,2,3):
        for u in range(4):items.extend(table(f'gainlearn_dev_{m}_{u}'))
    save('gainlearn_dev',items)
if __name__=='__main__':
    if len(sys.argv)==1:summary()
    else:pilot(*map(int,sys.argv[1:]))
