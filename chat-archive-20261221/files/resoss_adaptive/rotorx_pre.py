"""Shared task features for identical-width ablations across recorded sources."""
from rotorx_core import *
import rotorx_moment as dyn
from rotorx_spectral import predictive
sys.path.insert(0,str(ORIG))
import features as old
sys.path.pop(0)
assert Path(old.__file__).parent==ORIG
FAMILIES=('locked','slow','flex','diffuse','relative','free')
ARMS=('edges','half','split','reverse','frozen')
SPECS=('independent','spectral0','spectral1','spectral2')
NS=('fit2','dev2')
BENCH=('rotor2','rotor3','rotor4','sol2','sol3','sol4')
def convert(z):
    return z[...,0]+1j*z[...,1]
def pack(z):
    return np.stack([z.real,z.imag],axis=-1)
def old_features(history,ref,m,velocity):
    t=I-H+1
    w=velocity[:,None,None]
    s=history*char(-w*t[None,:,None]*np.array([1,m])[None,None,:])
    undo=char(velocity[:,None]*(T-H+1))
    u=ref*undo.conj()
    a=old.encode(s,u,k=m)
    n=len(history)
    xx=np.broadcast_to(a['hist'][:,None,:],(n,len(T),a['hist'].shape[-1]))
    g=np.concatenate([xx,a['evidence'],a['time']],axis=-1)
    pred=convert(a['cand'])*undo[:,:,None]**m
    return g,pred
def visible(hist,ref,m,N=512,arms=ARMS):
    if hist.shape!=(len(hist),H,2)or ref.shape!=(len(hist),len(T))or m not in (2,3,4):raise ValueError
    if not np.iscomplexobj(hist)or not np.iscomplexobj(ref)or not np.isfinite(hist).all()or not np.isfinite(ref).all():raise ValueError
    hist=hist.astype(np.complex128);ref=ref.astype(np.complex128)
    s=predictive(hist,ref,m,N=N)
    pp,vals,d=dyn.predict(hist,ref,m,s,arms=arms)
    xo,po=old_features(hist,ref,m,np.zeros(len(hist)))
    xv,pv=old_features(hist,ref,m,d['v'])
    xj,pj=old_features(hist,ref,m,s['ws'])
    h=T-H+1
    rates=['vx','vy','vr']
    c=np.column_stack([*[np.log(d[k]).clip(-10.,2.)/4. for k in rates],d['px'],d['py'],d['pr'],
        d['cc']/d['upper'],*[s['quality_'+kind]for kind in ('x','y','s')],
        *[np.cos(k)for k in (s['wx']-s['ws'],s['wy']-m*s['ws'],s['wx']-d['v'],
            s['wy']-d['w'],s['wy']-m*s['wx']-d['wd'])]])
    post=np.stack([s[k]for k in SPECS],axis=-1)
    b=np.stack([s['match'+str(j)].clip(-10.,5.)/4. for j in range(3)],axis=-1)
    base=np.broadcast_to(c[:,None,:],(len(hist),len(h),c.shape[-1]))
    mod=unit(hist[:,-1,1])[:,None]
    align=mod*char(s['ws'][:,None]*m*h)
    ctx=np.concatenate([base,b,abs(post),np.real(post*align[:,:,None].conj())],axis=-1)
    out=dict(raw=xo,ref=xv,joint=xj,info=ctx,praw=po,pref=pv,pjoint=pj,spec=post)
    for arm in arms:
        out[arm]=np.stack([pp[arm+'_'+f]for f in FAMILIES],axis=-1)
        out['v'+arm]=np.stack([vals[arm+'_'+f]for f in FAMILIES],axis=-1)
    out={k:(v.astype(np.complex64)if np.iscomplexobj(v)else v.astype(np.float32))for k,v in out.items()}
    if not all(np.isfinite(v).all()for v in out.values()):raise ArithmeticError
    return out
def file(name):
    return CACHE/f'{name}.npz'
def make(name):
    if file(name).exists():return
    d=data(name,False)
    start=time.perf_counter()
    # Read only observations; deliberately do not attach the responses here.
    records=[]
    for j in parts(len(d['hist']),192):
        records.append(visible(d['hist'][j],d['ref'][j],d['m']))
        if len(records)%15==0:print(name,len(records),round(time.perf_counter()-start,1),flush=True)
    archive(file(name),mixed(records))
    print(name,len(d['hist']),round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:make(s)
