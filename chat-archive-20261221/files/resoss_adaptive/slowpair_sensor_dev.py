"""Diagnostics of how much each hidden orbit attenuates residual gradient noise."""
from common import *
from slowpair_data import load,dump,ROOT,take,PILOT,pilot_path,file,extract
from slowpair_sensor import calibrate
def path(i):
    return ROOT/'slowpair_cache'/f'sensor_{i:02d}.npz'
TYPES={'s4':(1,1,2,4),'s8':(1,1,2,8),'move':(1,2,2,4),'full':(2,2,2,3)}
def prepare(worker,total):
    for i,(K,m,la)in enumerate(PILOT):
        if i%total!=worker or path(i).exists():continue
        start=time.perf_counter()
        x=load(pilot_path(i))['train']
        a=load(file(i))
        seed=int(a['seed'])
        out={}
        for name,args in TYPES.items():
            arr=[]
            for j in range(0,len(x['t']),256):
                v=take(x,slice(j,j+256))
                arr.append(calibrate(v,seed+j//256,*args))
            vals=np.concatenate(arr)
            out['mp'+name]=vals[:,0]
            out['ma'+name]=vals[:,1]
        for sty in ('mid','large'):
            from slowpair_head import predict
            from slowpair_data import STYLES
            z=np.concatenate([predict(x['y'][j:j+256],m,la,**STYLES[sty]) for j in range(0,len(x['t']),256)])
            out['teacher'+sty]=z
        dump(path(i),out)
        print(i,round(time.perf_counter()-start,2),flush=True)
def conditions():
    from slowpair_fit import Settings,replace
    sf=Settings()
    a={'crn':replace(sf,cv='none'),'fit':sf}
    a.update({k:replace(sf,variant=k)for k in TYPES})
    a.update({k:replace(sf,cv='none',method=k)for k in ('raw','rb','teachermid','teacherlarge')})
    return a
def fit(worker,total):
    from slowpair_fit import tensor,subset,train_many,evaluate,replace
    scores=[]
    for i,(K,m,la)in enumerate(PILOT):
        if i%total!=worker:continue
        start=time.perf_counter()
        raw=load(file(i))
        d=tensor(dict(raw['train'],**load(path(i))))
        v=tensor(raw['test'])
        s=int(raw['seed'])+9000
        b=la/np.sqrt(K)
        def score(p,a):
            t=v['t']
            return (t*(p-a)-.5*(p*p+a*a))
        g=score(b*v['p'].sum(-1),b*v['q'].sum(-1))
        for n in (1024,4096):
            group=[subset(d,slice(j,j+n)) for j in range(0,8192,n)]
            seeds=[s+j*2 for j in range(len(group))]
            for key,c in conditions().items():
                sf=replace(c,n=n)
                W,t=train_many(group,b,sf,seeds)
                p,a=evaluate(v,W,b,sf)
                vals=score(p,a)
                for j,z in enumerate(vals):
                    scores.append(dict(i=i,K=K,m=m,la=la,n=n,key=key,u=j,level=float(g.mean()),
                      score=float(z.mean()),diff=float((z-g).mean()),pre=float(t[j,0]),post=float(t[j,1]),alpha=float(t[j,2])))
        save(f'slowpair_sensor_dev_{worker}',scores)
        print(i,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':{'prep':prepare,'fit':fit}[sys.argv[1]](*map(int,sys.argv[2:]))
