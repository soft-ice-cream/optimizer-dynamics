"""Pre-calibration ranking, using only development trajectories."""
from model import *
import numba as nb
from hashlib import sha256
import sys,time
nb.set_num_threads(min(4,nb.config.NUMBA_NUM_THREADS))
THRESH=np.array([0.,.10,.15,.20,.25,.30,.325,.35,.375,.4,.425,.45,.475,.5,.55,.6,.7,.8,1.,1.25,1.5,2.])
GAINS=np.array([.2,.3,.4,.5,.6,.75,1.,1.25])
@nb.njit(cache=True,parallel=True)
def moments(b,u,y,starts,k):
    n,h=u.shape
    res=np.zeros((starts.shape[1],n,2))
    for i in nb.prange(n):
        last=-1;a=0.;B=0.
        for j in range(starts.shape[1]):
            t=starts[i,j]
            if last!=t:
                left=.25*h;power=.4*h;a=0.;B=0.
                for s in range(t,h):
                    v=b[i,s];bound=np.sqrt(max(left,0.));radius=np.sqrt(v*v+max(power,0.))
                    q=min(max(k*u[i,s],-bound,-radius-v),bound,radius-v)
                    a+=q*q
                    B+=q*(y[i,s]-v)
                    left-=q*q
                    power-=max(0.,q*(q+2*v))
                last=t
            res[j,i,0]=a/h
            res[j,i,1]=B/h
    return res
def proxy(mom):
    a,b=mom.T.reshape(2,2,-1)
    active=a>0.
    n=active.sum(1)
    if min(n)<200:return
    rate=active.mean(1)
    floor=max(((b<=0)&active).sum(1)/n)
    def metrics(g):
        x=g*(g*a-2*b)
        err=(x>0).sum(1)/n
        sl=np.maximum(x-.02,0.).mean(1)
        score=-x.mean(1)+.09*(x<=-.01).mean(1)+.02*(x<0.).mean(1)
        reserve=1.01e-5*g+max(.0008,4.6*g-.02)*np.log(80)/(.95*65536)
        valid=max(err)<=.038 and np.all(sl+reserve<=.0008*rate)
        return valid,score,err,sl/rate,x
    l,r=0,101
    if floor<=.038:
        while r>l+1:
            j=(r+l)//2
            if metrics(j/100.)[0]:l=j
            else:r=j
    g=l/100.
    _,score,err,sl,x=metrics(g or .01)
    return dict(proxy=g,score=score.mean(),activation0=rate[0],activation1=rate[1],
              max_error=max(err),floor=floor,max_sl=max(sl),gain0=-x[0].mean(),gain1=-x[1].mean())
def dev_input(m):
    b=[];y=[];u=[]
    for i in (0,1):
        tag='base' if m in ('difference','retuned') else m
        with np.load(WORK/f'obs_dev{i}_base.npz') as f:b.append(f['b'])
        with np.load(WORK/f'dev{i}.npz') as f:
            y.append(f['y'])
            if m=='difference':u.append((f['w']-.6*f['a'][:,N:])/.8-b[-1])
            else:
                with np.load(WORK/f'obs_dev{i}_{tag}.npz') as o:u.append(o['u'])
    return np.vstack(b),np.vstack(u),np.vstack(y)
def choose(m):
    b,u,y=dev_input(m)
    times=np.stack([threshold_times(u,t) for t in THRESH],axis=1)
    rows=[]
    for k in GAINS:
        mat=moments(b,u,y,times,k)
        for j,t in enumerate(THRESH):
            q=proxy(mat[j])
            if q is not None:rows.append(dict(method=m,threshold=t,gain=k,**q))
    opt=max(rows,key=lambda r:(r['proxy']>0,r['score'] if r['proxy'] else -r['floor'],r['score']))
    print(m,*(round(float(x),5) for x in list(opt.values())[1:]),flush=True)
    return dict(threshold=opt['threshold'],gain=opt['gain']),rows
def checksum():
    paths=[ROOT/f for f in ['protocol.md','selection.md','choose.py','train.py','inputs.py','model.py','cache.py',
                             'predict.py','calibrate.py','data.py','legacy_features.py','simulate.py','make_data.py']]
    paths+=[OUT/'frozen.json',*sorted(WEIGHTS.glob('*.*'))]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}
def lock():
    if json.loads((OUT/'lock.json').read_text())!=checksum():raise ValueError('Frozen model mismatch')
if __name__=='__main__':
    cfg={'legacy':dict(gain=1.),'oldgate':dict(gain=1.),'tuned':dict(gain=.7,threshold=.375)}
    rows=[];start=time.perf_counter()
    for m in ['retuned','difference',*NETS]:
        if '--watch' in sys.argv:
            tag='base' if m in ('difference','retuned') else m
            for j in (0,1):
                while not (WORK/f'obs_dev{j}_{tag}.npz').exists():
                    if time.perf_counter()-start>1800:raise TimeoutError(m)
                    time.sleep(2.)
            time.sleep(.3)
        cfg[m],r=choose(m);rows+=r
        write('development',rows)
    (OUT/'frozen.json').write_text(json.dumps(cfg,indent=2))
    (OUT/'lock.json').write_text(json.dumps(checksum(),indent=2))
    lock()
