"""Select deterministic operating points on dev only, never reading cal/test."""
from policy import *
import shutil,hashlib
SNAPS=(6,10,14,18,22,26,30,32)
ACTORS=['split273','split419','split991','splitfree273','splitfreq273','splittail273',
        'direct273','free273','freq273','tail273','direct419','direct991']
def assess(v,amp,cap):
    a,b=(v[:,:,0]*amp**2,v[:,:,1]*amp)
    n=(a>0).sum(1)
    if min(n)<100:return None
    rates=n/a.shape[1]
    # A preliminary ranking heuristic, not a statistical certificate.
    floor=((b<=0)&(a>0)).sum(1)/n
    def score(g):
        x=g*(g*a-2*b)
        return (x>0).sum(1)/n,np.maximum(x-.02,0.).mean(1),(-x+.09*(x<=-.01)+.02*(x<0)).mean(1)
    for g in np.arange(20,2,-1)/40.:
        if g>cap:continue
        risk,stop,utility=score(g)
        reserve=g*1.01e-5+max(.0008,4.6*g-.02)*np.log(80)/(.95*65536)
        if max(risk)<=.033 and np.all(stop+reserve<=.0008*rates):break
    else:
        g=0.
        risk,stop,utility=score(cap)
    return dict(proxy_g=g,score=utility.mean(),activation0=rates[0],activation1=rates[1],
                worst_error=max(risk),floor=max(floor),worst_excess=max(stop/rates))

def run():
    dev=[read('off_dev'+str(j)) for j in (0,1)]
    z,v,w=(np.vstack([d[k] for d in dev]) for k in ('z','v','w'))
    chosen={'legacy':{},'refit':{}}
    rows=[]
    def add(n,ep,c,off,ab,amp,thr=0.):
        q=assess(ab.reshape(2,-1,2),np.minimum(amp,c).reshape(2,-1)/c,c)
        if q:rows.append(dict(name=n,epoch=ep,offset=off,cap=c,threshold=thr,**q))
    for i,t in enumerate(BASE_THRESH):add('threshold',0,1.,0,w[:,i],np.ones(len(w)),t)
    def pick(n):
        r=max((q for q in rows if q['name']==n),key=lambda q:
              (q['proxy_g']>0,q['score'] if q['proxy_g']>0 else -q['floor'],q['score'],q['cap'],q['epoch']))
        if n=='threshold':chosen[n]=dict(threshold=r['threshold'])
        else:
            chosen[n]=dict(model=n,epoch=r['epoch'],offset=r['offset'],cap=r['cap'])
            shutil.copyfile(WORK/f"{n}_{r['epoch']}.npz",WEIGHTS/(n+'.npz'))
        print(n,chosen[n],*(round(float(r[k]),5) for k in ('proxy_g','score','activation0','activation1','worst_error','floor')),flush=True)
    pick('threshold')
    for n in ACTORS:
        for ep in SNAPS:
            with np.load(WORK/f'{n}_{ep}.npz') as f:y=logits(z,dict(f))
            for off in range(-1,9):
                t,amp=hard(y,off)
                ab=v[np.arange(len(t)),np.minimum(t//4,len(TIMES)-1)]
                for c in (.45,.7,1.):add(n,ep,c,off,ab,amp)
        pick(n)
    chosen['constant']=dict(chosen['split273'],constant=True,cap=1.)
    chosen['uncapped']=dict(chosen['split273'],cap=1.)
    for t in (.40,.45,.50,.55):
        chosen['threshold'+str(int(100*t))]=dict(threshold=t)
    write('development',rows)
    (OUT/'frozen.json').write_text(json.dumps(chosen,indent=2))
    paths=[OUT/'frozen.json',*sorted(WEIGHTS.glob('*.*')),ROOT/'policy.py',ROOT/'predict.py',ROOT/'data.py']
    (OUT/'lock.json').write_text(json.dumps({str(f.relative_to(ROOT).as_posix()):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},indent=2))
if __name__=='__main__':run()
