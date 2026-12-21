"""Development only. Independent physical data to assess a local linearization."""
from window_metric import *
import sensor_score as ss
import sensor_physics as sp
from orbit_test import SETTINGS
def metrics(y,n):
    a,b=np.split(y,2)
    t=np.quantile(a.reshape(-1,n).sum(1),.95)
    return dict(shift=np.sqrt(n)*(b.mean()-a.mean())/a.std(),power=(b.reshape(-1,n).sum(1)>t).mean(),
                sd=a.std(),alt_sd=b.std(),mean=a.mean(),alt=b.mean())
def variants(x,eps,lam):
    f=fetch(x,eps)
    old=ss.projected(ss.components(f['z'],eps),eps,lam)
    yield 'llr',old[0];yield 'local',old[1]
    for mode,noise in [('point','old'),('point','hf'),('rectangle','hf'),('window','old'),('window','hf')]:
        g=cells(f,eps,mode,noise)
        yield mode+'_'+noise,score(g,lam)
    yield 'soft',score(g,lam,temperature=.5)
    for c in (.7,.85,1.15,1.3):yield 'contrast'+str(c),score(g,lam,contrast=c)
    h=cells(f,eps,points=3)
    yield 'three',score(h,lam)
    yield 'three_soft',score(h,lam,temperature=.5)
    for c in (.7,.85,1.15,1.3):yield 'three_contrast'+str(c),score(h,lam,contrast=c)
def physical(s,N,eps,lam,stress=False):
    return np.concatenate([sp.draw(N,s+10000*k,eps,lam,'cpu',stress=stress,on=bool(k))['raw'] for k in (0,1)])
def run():
    sp.torch.set_num_threads(1)
    rows=[]
    for i,(name,eps,lam,n) in enumerate(SETTINGS):
        t=time.perf_counter()
        x=physical(900010000+100000*i,8192,eps,lam)
        data={}
        for b in np.split(x,len(x)//2048):
            for k,v in variants(b,eps,lam):data.setdefault(k,[]).append(v)
        for k,y in data.items():
            rows.append(dict(case=name,key=k,**metrics(np.concatenate(y),n//4)))
        print(name,round(time.perf_counter()-t,2),{r['key']:round(float(r['shift']),3)for r in rows[-len(data):]},flush=True)
        save('window_dev',rows)
if __name__=='__main__':run()
