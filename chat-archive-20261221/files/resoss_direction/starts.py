"""Frozen trigger. Cache observable inputs only, never use y to pick a start."""
from data import *
from policy import propose,decision_features
from predict import weight,limited,raw,measurements
from vpolicy import choose_v
RULES={'main':(1.,.254),'tuned':(.7,.294),'wide':(1.,.254)}
def start_times(a,h,p,b,u):
    z=decision_features(a,h,p,b,u)
    def hit(q):
        f=np.abs(u)>q
        return np.where(f.any(1),f.argmax(1),H)
    return dict(main=choose_v(z,weight('v273'),2.)[0],tuned=hit(.375),wide=hit(.30))
def stats(d,r):
    return (d*d).mean(1),(d*r).mean(1)
def move(b,x,t,gain=1.):
    return limited(b,np.where(np.arange(b.shape[1])>=t[:,None],gain*x,0.))
def cache(name):
    with np.load(WORK/(name+'.npz')) as d:a,h,p=d['a'],d['pre'],d['pos']
    out=[]
    for j in range(0,len(p),128):
        i=slice(j,j+128)
        b,u=propose(a[i],h[i],p[i])
        out.append(dict(b=b,u=u,**start_times(a[i],h[i],p[i],b,u)))
    np.savez(WORK/f'gate_{name}.npz',**{k:np.concatenate([o[k] for o in out]) for k in out[0]})
    print('cached',name,flush=True)
def reconstruct(a,h,p,method='both273',rule='main',calibrated=False,details=False):
    a,h,p=measurements(a,h,p)
    gain,g=RULES[rule]
    if calibrated:
        if rule!='main':raise ValueError('no calibration for auxiliary gates')
        g=json.loads((OUT/'scales.json').read_text())[method]
    out=[]
    for j in range(0,len(p),128):
        i=slice(j,j+128)
        b,u=propose(a[i],h[i],p[i])
        t=start_times(a[i],h[i],p[i],b,u)[rule]
        v=u if method=='old' else raw(a[i],h[i],p[i],[method])[1][:,0]
        d=move(b,v,t,gain)
        out.append(dict(pred=b+g*d,base=b,direction=d,start=np.where(g>0,t,H)))
    outputs={k:np.concatenate([o[k] for o in out]) for k in out[0]}
    return outputs if details else outputs['pred']
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(cache,['learn0','learn1','dev0','dev1','cal0','cal1','test0','test1','test2']))
