"""Development and study data. Simulation and feature timing are kept separate."""
from common import *
from period_store import load,dump
from modalnet_data import pilot_path,PILOT
STYLES={'base':dict(),'mid':dict(sensor=3),'large':dict(thermal=2,clock=3,sensor=5),
        'sensor':dict(thermal=1,clock=3,sensor=7),'fixed':dict(thermal=1,clock=1,sensor=0)}
def extract(y,m,la,style):
    import slowpair_head as sh
    return sh.observation(y,m,la,**STYLES[style])
def take(d,idx):
    return {k:x[idx]if np.ndim(x)>0 else x for k,x in d.items()}
def pack(d,seed,train=True,style='base',added=(),choices=None):
    m=int(d['m']);K=int(d['K']);la=float(d['la']);b=la/np.sqrt(K)
    y=d['y'];a=d['ant']
    p,c=extract(y,m,la,style)
    q,h=extract(a,m,la,style)
    r=dict(t=d['t'],p=p,c=c,q=q,h=h)
    if train:
        from slowpair import control_bundle,orbit,basis,sphere,conditional_values
        cfg={} if not choices else choices
        z=control_bundle(d,seed,**cfg)
        g,w=extract(z['yp'],m,la,style)
        e,v=extract(z['ya'],m,la,style)
        r.update(rb=d['rb'],mp=z['mp'],ma=z['ma'],g=g,w=w,e=e,v=v)
        if added:
            from posterior_gate import AMP
            for name in added:
                n,rates,flags=2,3,2;method='sphere'
                if name=='partial':n=rates=flags=1
                elif name=='clock':n=rates=1
                elif name=='duo':method='two'
                elif name=='iid':method='iid'
                elif name=='dense':n=3;rates=4
                else:raise KeyError(name)
                a=orbit(d['D'],d['v'],d['shared'],n,rates,flags)
                z=basis(d['proxy'],d['x'],d['V'],a,m,la)
                theta=sphere(d['t'],np.random.default_rng(seed),method)
                v0,v1=conditional_values(z,d['t'],theta,b*AMP)
                r['mp'+name]=v0;r['ma'+name]=v1
    else:
        if 'pre' in d:
            r['pre']=d['pre'];r['post']=d['post']
        for ext in added:
            import slowpair_head as sh
            r['ext'+ext]=np.stack([sh.predict(x,m,la,**STYLES[ext])for x in (y,a)],1)
    if not all(np.isfinite(x).all()for x in r.values()):raise ArithmeticError('Invalid inputs')
    return r

def file(i,style='base'):
    return ROOT/'slowpair_cache'/f'dev_{i:02d}_{style}.npz'
def many(d,seed,train=True,style='base',added=(),batch=256):
    n=len(d['t'])
    vals=[pack(take(d,slice(j,j+batch)),seed+j//batch,train,style,added)for j in range(0,n,batch)]
    return {k:np.concatenate([v[k]for v in vals])for k in vals[0]}
def pilot(worker,total,style='base'):
    for i,(K,m,la) in enumerate(PILOT):
        target=file(i,style)
        if i%total!=worker or target.exists():continue
        start=time.perf_counter()
        d=load(pilot_path(i))
        seed=int(d['train']['seed'])+40000
        tr=many(d['train'],seed,True,style,('partial','clock','duo','iid')if style=='base'else ())
        test=many(d['test'],seed,False,style,('mid','large','fixed')if style=='base'else ())
        dump(target,dict(i=i,K=K,m=m,la=la,seed=seed,train=tr,test=test))
        print(i,style,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':pilot(int(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
