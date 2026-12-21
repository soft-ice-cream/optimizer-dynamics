"""Development set selection. This procedure does not inspect held-out calibration or test losses."""
from voffline import *
from hashlib import sha256
import shutil
ACTORS=['v273','v419','v991','vfreq273','vtail273','vfree273']
def proxy(ab,s):
    a,b=(ab[:,0]*s*s).reshape(2,-1),(ab[:,1]*s).reshape(2,-1)
    m=a>0;n=m.sum(1)
    if np.min(n)<100:return None
    floor=max(((b<=0)&m).sum(1)/n)
    def ev(g):
        x=g*(g*a-2*b)
        return (x>0).sum(1)/n,np.maximum(x-.02,0).mean(1),(-x).mean(1),(x<0).mean(1),(x<=-.01).mean(1)
    def feasible(g):
        risk,stop,*_=ev(g)
        rem=g*1.01e-5+max(.0008,4.6*g-.02)*np.log(80)/(.95*65536)
        return max(risk)<=.041 and np.all(stop+rem<=.0008*m.mean(1))
    g=0.
    if floor<.041:
        for j in range(32,9,-1):
            if feasible(j/100.):g=j/100.;break
    risk,stop,gain,eff,material=ev(g or .32)
    return dict(proxy_g=g,score=np.mean(gain+.09*material+.02*eff),gain0=gain[0],gain1=gain[1],
                eff0=eff[0],eff1=eff[1],worst_error=max(risk),floor=floor)
def run():
    ds=[read('grid_vdev'+str(i)) for i in (0,1)]
    z,v=[np.vstack([x[k] for x in ds]) for k in ('z','v')]
    def fixed(th,k):return dict(threshold=float(th),gain=float(k),cap=1.)
    chosen={'legacy':fixed(.60,1.),'refit':fixed(.60,1.),'t40':fixed(.40,1.),
            't375':fixed(.375,1.),'t35':fixed(.35,1.),'t325':fixed(.325,1.),'t30':fixed(.30,1.),
            'first':dict(model='split273',cap=.45)}
    rows=[]
    def add(n,ep,o,t,k,ab,s):
        q=proxy(ab,s)
        if q:rows.append(dict(name=n,epoch=ep,offset=float(o),threshold=t,k=k,**q))
    def best(n):
        q=max((r for r in rows if r['name']==n),key=lambda r:
              (r['proxy_g']>0,r['score'] if r['proxy_g']>0 else -r['floor'],r['score'],r['epoch']))
        print(n,*(round(v,5) for v in list(q.values())[1:]),flush=True)
        return q
    for j,t in enumerate(TH):
        for i,k in enumerate(GAINS):add('tuned',0,0,t,k,v[:,len(TIMES)+j,i],np.ones(len(z)))
    q=best('tuned')
    chosen['tuned']=fixed(q['threshold'],q['k'])
    for name in ACTORS:
        for ep in range(4,33,4):
            y=logits(z,dict(np.load(WORK/f'{name}_{ep}.npz')))
            for o in np.arange(-1.,4.01,.25):
                t,s,k=decode(y,z,o)
                ab=v[np.arange(len(z)),t//4,np.searchsorted(GAINS,k)]
                add(name,ep,o,0.,0.,ab,s)
        q=best(name)
        chosen[name]=dict(model=name,epoch=q['epoch'],offset=q['offset'],cap=MAXIMUM)
        shutil.copyfile(WORK/f"{name}_{q['epoch']}.npz",WEIGHTS/(name+'.npz'))
    chosen['fixed_output']=dict(chosen['v273'],constant=True,unit=True)
    write('vdevelopment',rows)
    (OUT/'vfrozen.json').write_text(json.dumps(chosen,indent=2))
    paths=[OUT/'vfrozen.json',*sorted(WEIGHTS.glob('v*.npz')),ROOT/'vpolicy.py',ROOT/'vtrain.py',ROOT/'vchoose.py',OUT/'lock.json']
    (OUT/'vlock.json').write_text(json.dumps({str(f.relative_to(ROOT).as_posix()):sha256(f.read_bytes()).hexdigest() for f in paths},indent=2))
if __name__=='__main__':run()
