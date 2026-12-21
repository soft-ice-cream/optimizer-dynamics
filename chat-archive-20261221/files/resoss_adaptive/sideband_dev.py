"""Development only. Evaluate precision gains and cost of using residual frequency bins."""
from sideband import *
from window_dev import metrics,physical,sp,ss,SETTINGS
def variants(y,eps,lam):
    f=fetch(y,eps)
    yield 'llr',ss.projected(ss.components(f['z'],eps),eps,lam)[0]
    yield 'window',score(cells(f,eps,noise='old'),lam)
    yield 'window3',score(cells(f,eps,points=3),lam)
    for p in (1,3,5,12):
        for phy in (False,True):
            g=grid(y,f,eps,p=p,physical=phy)
            yield f'p{p}_{int(phy)}',score(g,lam)
            if p==5:
                yield f'p{p}_{int(phy)}_t',score(g,lam,.25)
                yield f'p{p}_{int(phy)}_o',score(grid(y,f,eps,p=p,physical=phy,noise='old'),lam)
                yield f'p{p}_{int(phy)}_grid',score(grid(y,f,eps,p=p,physical=phy,points=3),lam)
def run():
    sp.torch.set_num_threads(1)
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        t=time.perf_counter()
        x=physical(901010000+100000*i,8192,eps,lam)
        data={}
        for ix,b in enumerate(np.split(x,len(x)//512)):
            for k,v in variants(b,eps,lam):data.setdefault(k,[]).append(v)
            if ix%8==7:print(name,ix,round(time.perf_counter()-t,1),flush=True)
        for k,y in data.items():
            rows.append(dict(case=name,key=k,**metrics(np.concatenate(y),n//4)))
        print(name,round(time.perf_counter()-t,2),{r['key']:round(float(r['shift']),3)for r in rows[-len(data):]},flush=True)
        save('sideband_dev',rows)
if __name__=='__main__':run()
