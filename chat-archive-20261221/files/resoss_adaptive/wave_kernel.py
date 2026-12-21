"""Angular response reconstruction by a truncated harmonic prior.
Every matrix acts along angles. A common linear map is shared by the 38 fields.
"""
from curve_fourier import *
from gate_curve import _integrate
from scipy.linalg import solve as dense_solve
SPLITS=['local','harmonic','foreign','kernel','gaussian','wrong','all','flat']
SETTINGS={'kernel':(.1,.3,1.,3.),'wrong':(.1,.3,1.,3.),'all':(.1,.3,1.,3.),
          'gaussian':(.12,.18,.24,.32,.45,.65,1.),'flat':(.1,.3,1.,3.)}

def trend(x,m,spacing):
    u=spacing*x[:,None]*np.arange(1,m+1)
    return np.column_stack([np.ones(len(x)),np.cos(u),np.sin(u)])

def kernel(x,y,d,kind,param):
    k=d.m
    if kind=='wrong':k=2 if k==3 else 3
    spacing=2
    if kind=='all':k=2*d.m;spacing=1
    if kind=='gaussian':
        return np.exp(-.5*((x[:,None]-y)/param)**2)
    if kind=='flat':
        v=trend(x,2*k,spacing)@trend(y,2*k,spacing).T
        return v+param**2*np.exp(-.5*((x[:,None]-y)/.30)**2)
    x0=trend(x,k,spacing);y0=trend(y,k,spacing)
    a=x0@y0.T
    u=trend(x,2*k,spacing)@trend(y,2*k,spacing).T-a
    # First corrections at the final phase. A smooth residual accounts for
    # variations in the ramp and higher terms. This is a chosen prior.
    s=(x[:,None]*y*a + d.tau**2*u)/(2*pi*d.K)**2
    r=np.exp(-.5*((x[:,None]-y)/.25)**2)/(2*pi*d.K)**2
    return a+s+param**2*r

@lru_cache(maxsize=1000)
def weight(d,n,kind,param=1.):
    if kind=='local' or n>21:return weights_interp(n,'12')
    u=categories(d)[0];x=u[80:241:160//(n-1)]
    L=matrix(x,n)
    if kind in ('harmonic','foreign'):
        w=fourier_weights(d,n,kind)
    else:
        a=kernel(x,x,d,kind,param)
        b=kernel(u,x,d,kind,param)
        # Residual interpolation preserves the knot values. Adding a
        # constant to all nodal values must add exactly that constant.
        H=np.eye(n)-np.ones((n,n))/n
        mat=dense_solve(a+1.e-7*np.eye(n),H,assume_a='pos')
        w=L+(b-L@a)@mat
    t=np.sum(abs(w-L),1)
    w=L+(w-L)/np.maximum(1.,t[:,None]/4.)
    i=np.arange(n)
    w[80+i*(160//(n-1))]=np.eye(n)
    assert np.max(abs(w.sum(1)-1.))<1.e-6
    return np.tile(i.astype(np.int64),(len(u),1)),np.ascontiguousarray(w)

def predict_field(F,d,y,kind,param=1.):
    u,p=categories(d)
    j,a=weight(d,F.shape[1],kind,param)
    v=_integrate(np.ascontiguousarray(F),j,a,phase_rotation(u,d,False),p,y,MULT,CUBIC)
    if not np.isfinite(v).all():raise ArithmeticError('integrate')
    return v
def amp(F):return np.sqrt(2.*(F[:,:,:4].reshape(len(F),-1,2,2)**2).sum(3)).max((1,2))
def grid():
    return [(k,h)for k in SPLITS for h in SETTINGS.get(k,(1.,))]
def tune_path(k,r):
    return ROOT/'wave_dev'/f'{k}_{r:02d}.npz'
def tune_data(k,r):
    dest=tune_path(k,r)
    if dest.exists():return
    z,t,y,a,d=hold_training(k,r)
    p=categories(d)[0][80:241:8]
    f=encode_many(z,t,d,p)
    w=physics_prior(a['X'])
    vv=[]
    for h,b in enumerate([f[:,::2],f]):
        v=np.column_stack([guarded(physics_log(predict_field(b,d,y,name,v),w)[:,None],y)[:,0]-a['ref']
                         for name,v in grid()])
        assert abs(v[:,0]-a['error'][:,h]).max()<1.e-9
        vv.append(v)
    dump(dest,dict(error=np.stack(vv,2),peak=np.column_stack([amp(f[:,::2]),amp(f)]),
         kind=np.array([k for k,v in grid()]),param=np.array([v for k,v in grid()])))
def tune_worker(j,b):
    for i,k in enumerate(TRAIN_KEYS):
        if i%b!=j:continue
        for r in [4,5]:
            tune_data(k,r)
            print(k,r,flush=True)

def calibrate():
    a=[load(tune_path(k,r)) for k in TRAIN_KEYS for r in (4,5)]
    for x in a:assert list(zip(x['kind'],x['param']))==grid()
    z=np.concatenate([v['error']for v in a],0)
    y=np.concatenate([v['peak']for v in a],0)
    rows=[];chosen=[]
    for k in SPLITS:
        trial=[]
        for i,(name,param)in enumerate(grid()):
            if name!=k:continue
            for cut in (2.5,3.,3.5,4.,4.5,5.,8.):
                v=np.where(y>cut,z[:,0],z[:,i])
                x=abs(v)
                s=(x.mean(0)/abs(z[:,0]).mean(0)).mean()
                trial.append(dict(kind=k,param=param,cut=cut,value=s,n11=x[:,0].mean(),
                      n21=x[:,1].mean(),below11=x[y[:,0]<3.,0].mean(),below21=x[y[:,1]<3.,1].mean(),
                      max11=x[:,0].max(),max21=x[:,1].max()))
        rows+=trial;best=min(trial,key=lambda t:t['value'])
        chosen.append(best)
        print(k,*[round(float(u),8)for u in list(best.values())[1:]],flush=True)
    save('wave_dev_trials',rows);save('wave_dev_selection',chosen)

def parameters():
    return {a['kind']:(float(a['param']),float(a['cut']))for a in table('wave_dev_selection')}
def decide_field(F,d,y,kind,choices):
    if kind=='local' or F.shape[1]>21:return high(F,d,y)
    q,v=choices[kind]
    flag=amp(F)>v
    out=np.empty((len(y),8))
    if flag.any():out[flag]=high(F[flag],d,y[flag])
    if (~flag).any():out[~flag]=predict_field(F[~flag],d,y[~flag],kind,q)
    return out
if __name__=='__main__':
    if sys.argv[1]=='tune':tune_worker(*map(int,sys.argv[2:]))
    else:calibrate()
