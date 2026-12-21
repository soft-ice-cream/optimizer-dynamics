"""Two partial force gains with or without hiding the initial state. Fresh seeds only."""
from common import *
from duo_plan import N,TEST,LARGE,K,TAU,AMP
from period_store import dump,load
DEVS=[(m,u)for u in range(4)for m in (1,2,3)]
def seed(m,u,dev=True):
    return (2600000000 if dev else 2620000000)+m*3000000+u*50000
def path(m,u,dev=True):
    return ROOT/'twogain_cache'/f'{"dev"if dev else "formal"}_{m}_{u}.npz'
def arrays(batch):
    return {k:np.concatenate([t[k]for t in batch if k in t])for k in batch[0]}
def build(m,n,s,kind='train'):
    import duo_physics as ph
    import duo_moments as moments
    import duo_precision as gate
    import duoinit_core as ini
    import duo_obs as obs
    import duo_challenger_bridge as bridge
    rows=[];xx=[];alt=[]
    for j in range(0,n,256):
        i=s+j//256
        b=min(256,n-j)
        d=ph.draws(b,K,m,i)
        t=np.random.default_rng(i+1000).uniform(-AMP,AMP,(b,2))
        r=dict(theta=t)
        if kind=='test':y=ph.labels(d,m,t,fast=True)[0]
        else:
            full=kind=='train'and j<N
            if full or kind in ('minimum','reduced','reducedH','reducedM'):
                y,e=ini.labels(d,m,t)
                z=ini.static_law(d,m,y)
                r['diff']=e['reduced']-e['minimum']
                r.update(score=e['reduced'],peak=e['peak'])
                for opt in ('M','H'):
                    if not full and ((opt=='H'and kind=='reducedM')or (opt=='M' and kind not in ('reducedM','reduced'))):
                        continue
                    B,g=gate.gate(z,z[opt])
                    for k in (('minimum','reduced') if full else('minimum',)if kind=='minimum'else('reduced',)):
                        r['label_'+k+opt]=moments.correct(t,e[k],B,4)
                if full:
                    r['label_approx']=g
                    for a in (.5,.75):
                        r['label_part'+str(int(a*100))]=r['label_minimumH']*(1.-a)+r['label_reducedH']*a
            else:
                y,e=ph.labels(d,m,t,fast=True)
            if full or kind=='local':
                v,fc=ph.labels(d,m,t,blind=True)
                if abs(v-y).max()>1.e-8:raise ArithmeticError('physical model changed')
                law=obs.teacher(d,m,y)
                B,_=gate.gate(law,law['M'])
                r['label_local4']=moments.correct(t,fc['fc'],B,4)
                if full:
                    r['label_known']=moments.correct(t,e['minimum'],B,4)
            if kind in ('train','rb'):
                r['label_rb']=moments.raw_integral(t,e['path'],e['energy'])
            r['label_hard']=moments.poly(t/AMP)
        raw=obs.features(y,m)
        nxt=bridge.all_forms(y,m,raw=raw)['full']
        alt.append({k:raw[k]for k in ('s','h','p')})
        xx.append(dict(raw,**nxt))
        rows.append(r)
    return dict(**arrays(rows),m=m,tau=TAU,amp=AMP,y=arrays(xx),raw=arrays(alt),seed=s)
def pair(m,u,dev=True):
    s=seed(m,u,dev)
    tr=build(m,LARGE,s)
    te=build(m,TEST,s+12000,'test')
    return {k+w:v for k,t in [('tr_',tr),('te_',te)]for w,v in t.items()}
def read(m,u,train=True,dev=True):
    p='tr_'if train else'te_'
    out={k[len(p):]:v for k,v in load(path(m,u,dev)).items()if k.startswith(p)}
    assert int(out['seed'])==seed(m,u,dev)+(0 if train else 12000)
    return out
def run(dev=True,worker=0,total=1,reps=24):
    cases=DEVS if dev else [(m,u)for u in range(reps)for m in (1,2,3)]
    for j,(m,u)in enumerate(cases):
        f=path(m,u,dev)
        if j%total!=worker or f.exists():continue
        s=time.perf_counter()
        a=pair(m,u,dev)
        x=a['tr_y']
        h=np.maximum(AMP*abs(x['s']).max((1,2)),AMP**2*np.linalg.eigvalsh(x['h']).max((1,2)))
        for k,v in a.items():
            for z in (v.values()if isinstance(v,dict)else(v,)):
                if not np.isfinite(z).all():raise ArithmeticError(k)
        dump(f,a)
        print(m,u,round(time.perf_counter()-s,2),np.quantile(h,[.95,.999,1.]).round(3),flush=True)
if __name__=='__main__':run(sys.argv[1]=='dev',*map(int,sys.argv[2:]))
