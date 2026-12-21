"""Query-local predictors for acoustic evaluation. Labels are never loaded here."""
from rotorx_audio_data import *
from rotorx_audio_filter import GRID, estimates
from rotorx_pre import old_features, dyn
HYPOTHESES=('dynamic','frozen','map','linear','smooth')
TRAIN=('fit2','dev2')
TARGET=tuple(name+str(m)for name in LATE+OLD for m in (2,3,4))+('vibrato2',)
def file(name):return CACHE/f'audio_{name}.npz'
def canonical(history):
    return dyn.velocity(unit(history[:,:,0]))
def visible(history,ref,m):
    n=len(history)
    if history.shape!=(n,H,2)or ref.shape!=(n,len(T))or m not in (2,3,4):raise ValueError
    if not all(np.iscomplexobj(v)and np.isfinite(v).all()for v in (history,ref)):raise ArithmeticError
    out,quality=estimates(history,ref,m,HYPOTHESES)
    # The global rotation is fixed exclusively from past fundamental phases.
    context,prior=old_features(history,ref,m,canonical(history))
    prior*=np.abs(ref[:,:,None])>0.
    out.update(context=context,prior=prior,**quality)
    if not all(np.isfinite(v).all()for v in out.values()):raise ArithmeticError
    return {k:v.astype('F'if np.iscomplexobj(v)else'f')for k,v in out.items()}
def prepare(name):
    if file(name).exists():return
    d=sample(name[:-1],int(name[-1]))
    start=time.perf_counter()
    rows=[]
    for j in parts(len(d['ids']),512):
        rows.append(visible(d['hist'][j],d['ref'][j],d['m']))
        if len(rows)%10==0:print(name,len(rows)*512,round(time.perf_counter()-start,1),flush=True)
    data=mixed(rows)
    assert data['prior'].shape[-1]==20 and all(data[k].shape[-1]==24 for k in HYPOTHESES)
    archive(file(name),data)
    print(name,len(d['ids']),round(time.perf_counter()-start,1),flush=True)
def check(name):
    d=sample(name[:-1],int(name[-1]))
    z=load(file(name))
    subset=np.arange(0,len(d['ids']),max(1,len(d['ids'])//83))
    h=d['hist'][subset];r=d['ref'][subset].copy()
    rng=np.random.default_rng(2310000542+int(name[-1]))
    r[:,1:]=rng.normal(size=r[:,1:].shape)+1j*rng.normal(size=r[:,1:].shape)
    test=visible(h,r,d['m'])
    leak=max(abs(test[k][:,0]-v[subset,0]).max()for k,v in z.items())
    if leak>=1.e-5:raise ArithmeticError(leak)
    rows=[]
    for k in HYPOTHESES:
        p=z[k]
        assert abs(p).max()<=1.00001
        if np.any(d['ref']==0.):assert np.all(p[d['ref']==0.]==0.)
        u=z.get(k+'_error',np.zeros(p.shape))
        rows.append(dict(name=name,k=k,n=len(p),silent=np.sum(d['ref']==0.),leak=leak,
            mean=u.mean(),large=np.mean(u>.01),maximum=u.max()))
    write('audio_check_'+name,rows)
if __name__=='__main__':
    for name in sys.argv[1:]or TRAIN+TARGET:
        prepare(name)
        check(name)
