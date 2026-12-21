"""Screen reduced scores and determine whether covariance conditioning warrants compression."""
from projected_window import *
from window_dev import physical,sp,ss,SETTINGS
from side_learning_dev import assess
def run():
    sp.torch.set_num_threads(1)
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        s=947100000+i*100000;t=time.perf_counter()
        y=physical(s,8192,eps,lam)
        data={}
        for j,b in enumerate(np.split(y,len(y)//512)):
            f=fetch(b,eps)
            T=grid(b,f,eps,5,True)
            d={'full':score(T,lam),'llr':ss.projected(ss.components(f['z'],eps),eps,lam)[0]}
            for p,h in ((1,False),(3,False),(3,True),(5,True),(5,False)):
                v,o=values(b,eps,p,True,h)
                key=f'proj{p}'+('_d' if h else '')
                d[key]=score(v,lam)
                d['trial']=score(o,lam)
                q=v.copy();q[:,:,0]=T[:,:,0]
                d[key+'_clock']=score(q,lam)
            for k,x in d.items():data.setdefault(k,[]).append(x)
        data={k:np.concatenate(v)for k,v in data.items()}
        truth=data['full']
        for key,l in data.items():
            corr=np.corrcoef(truth,l)[0,1]
            rows.append(dict(case=name,key=key,corr=corr,mse=((l-truth)**2).mean()/np.mean(truth**2),**assess(l,n//4)))
        save('proj_window_dev',rows)
        print(name,round(time.perf_counter()-t),[(r['key'],round(r['shift'],2),round(r['corr'],3),round(r['auc'],4))for r in rows[-len(data):]],flush=True)
if __name__=='__main__':run()
