"""Inference from one channel. No labels, trigger, future channels or metadata."""
from rotorx_core import *
from rotorx_spectral import regression,circle,softmax
def inputs(history,current,m,h):
    x=np.asarray(history);f=np.asarray(current)
    if (x.ndim!=3 or x.shape[1:]!=(12,2) or f.shape!=(len(x),) or
        not np.iscomplexobj(x) or not np.iscomplexobj(f) or not len(x) or
        not np.isfinite(x).all() or not np.isfinite(f).all() or
        not isinstance(m,(int,np.integer)) or m not in (2,3,4) or h not in HORIZONS):
        raise ValueError('history [batch,12,2] and current [batch] must be finite complex values; m=2,3,4; h=1,2,4,8')
    return x.astype(complex),f.astype(complex)
def harmonic(history,current,m,h,N=2048):
    """Strictly constant shared frequency, chunked to bound memory."""
    p,f=inputs(history,current,m,h)
    if not isinstance(N,(int,np.integer))or N<128:raise ValueError(N)
    t=H-1+h
    j=(m*np.arange(N))%N
    ph=char(t*circle(N))
    def chunk(a):
        x,y=p[a].transpose(2,0,1)
        q=f[a,None]
        fx=np.fft.fft(x,n=N)+q*ph.conj()
        fy=np.fft.fft(y,n=N)[:,j]
        lx=regression(fx,H+1,np.sum(abs(x)**2,axis=1,keepdims=True)+abs(q)**2,.08)[0]
        ly,mean=regression(fy,H,np.sum(abs(y)**2,axis=1,keepdims=True),.08)
        return np.sum(softmax(lx+ly,axis=1)*mean*ph[j],axis=1)
    return np.concatenate([chunk(a)for a in parts(len(p),96)])
def neural(history,current,m,h,model=None):
    """Five-source-seed study, first seed by default. No PyTorch at inference."""
    from rotorx_model import visible,infer,weights_file
    p,f=inputs(history,current,m,h)
    if model is None:model=load(weights_file('half',2300300000))
    k=HORIZONS.index(h)
    def chunk(a):
        ref=np.zeros((len(p[a]),4),complex)
        ref[:,k]=f[a]
        x=visible(p[a],ref,m,arms=('half',))
        return infer(x,model)[:,k]
    return np.concatenate([chunk(a)for a in parts(len(p),96)])
def check():
    from rotorx_model import visible,infer,weights_file
    from rotorx_spectral import predictive
    model=load(weights_file('half',2300300000))
    rng=np.random.default_rng(2300814700)
    z=char(rng.normal(size=(64,H,2)))*rng.uniform(.02,1.,size=(64,H,2))
    r=char(rng.normal(size=(64,4)));r[0]=0;z[1]=0
    high=0.
    for m in (2,3,4):
        a=infer(visible(z,r,m,arms=('half',)),model)
        b=predictive(z,r,m,N=2048,sigmas=(0.,))['spectral0']
        for j,h in enumerate(HORIZONS):
            actual=neural(z,r[:,j],m,h,model)
            lower=harmonic(z,r[:,j],m,h)
            high=max(high,np.max(abs(actual-a[:,j])),np.max(abs(lower-b[:,j])))
    if high>1.e-8:raise ArithmeticError(high)
    rows=[]
    for batch in (1,64):
        for k,predict in {'neural':lambda x,y:neural(x,y,2,4,model),
                          'spectral512':lambda x,y:harmonic(x,y,2,4,512),
                          'spectral2048':lambda x,y:harmonic(x,y,2,4)}.items():
            a=z[-batch:];b=r[-batch:,0]
            predict(a,b)
            times=[]
            for j in range(9):
                start=time.perf_counter_ns();predict(a,b)
                times.append((time.perf_counter_ns()-start)*1.e-6)
            rows.append(dict(method=k,batch=batch,median_ms=float(np.median(times)),
                         per_record_ms=float(np.median(times))/batch,low_ms=min(times),high_ms=max(times),check=high))
            print(rows[-1])
    write('cpu',rows)
if __name__=='__main__':check()
