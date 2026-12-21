"""Reproducible input-only deployment smoke test. No experiment caches needed."""
from rotorx_path_api import archive_calibration,predict
from rotorx_api import harmonic
from rotorx_core import *
def history():
    seed=2314410001
    rng=np.random.default_rng(seed)
    t=np.arange(16)
    common=t*rng.uniform(-.18,.18,size=(8,1))+.035*np.cumsum(rng.normal(size=(8,len(t))),axis=1)
    a=rng.uniform(.4,1.2,size=(8,1,2))*char(rng.uniform(-np.pi,np.pi,size=(8,1,2)))
    z=a*char(np.array([1.,2.])*common[...,None])
    z+=.07*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape))
    return z[:,:12].copy(),z[:,-1,0].copy()
def run(neural=False):
    x,r=history();profile=archive_calibration(0)
    methods={k:lambda x,r,k=k:predict(x,r,2,4,.2,profile,method=k)for k in ('constant','linear','finite')}
    methods['uniform']=lambda x,r:harmonic(x,r,2,4,N=4096)
    if neural:
        from rotorx_api import neural as half
        methods['neural']=lambda x,r:half(x,r,2,4)
    out=[]
    for method,f in methods.items():
        v=f(x,r)
        if not np.isfinite(v).all()or abs(v).max()>1.00001:raise ArithmeticError(method)
        separate=np.concatenate([f(x[j],r[j])for j in parts(len(x),1)])
        delta=np.max(abs(v-separate))
        if delta>1.e-5:raise ArithmeticError((method,delta))
        for j,z in enumerate(v):
            out.append(dict(method=method,index=j,real=z.real,imag=z.imag,batch_error=delta))
    return out
def check():
    rows=run('--neural'in sys.argv)
    if '--record'in sys.argv:
        if '--neural'not in sys.argv:raise ValueError('--record requires --neural')
        write('light_example',rows)
    expected={(r['method'],int(r['index'])):complex(float(r['real']),float(r['imag']))for r in read('light_example')}
    error=max(abs(complex(r['real'],r['imag'])-expected[r['method'],r['index']])for r in rows)
    if error>1.e-5:raise ArithmeticError(error)
    print(f'PASS {len(rows)} predictions, max replay error {error:.3g}, max batch error {max(r["batch_error"]for r in rows):.3g}')
if __name__=='__main__':check()
