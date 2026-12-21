"""Pilot diagnostics for the slow polar likelihood; held out of final tests."""
from common import np,save,time
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_audit_study import metrics
from ends_audit_local import predict as local
from ends_layer import shortcut
import ends_geo_block as block
from scipy.optimize import minimize_scalar

DESIGN=[(m,K,c)for K,c in [(12,8.64),(12,1.),(12,.36),(12,.03),(48,1.),(48,.1)]for m in (3,2,1)]
def pair(i,seed,n=256):
    m,K,c=DESIGN[i];tau=c/K
    d=draws(n,K,m,seed)
    a=simulate(d,m,AMP,tau)[0];b=simulate(d,m,-AMP,tau)[0]
    eps=d[9][:,:,:,0]+1j*d[9][:,:,:,1]
    gap=(a-b)/d[6][:,None,:]
    h=.5*(gap.conj()*eps).real.sum((1,2))
    shift=.25*(abs(gap)**2).sum((1,2))
    return np.concatenate([a,b]),np.tanh(np.r_[h+shift,h-shift]),m,K,c,tau,AMP*np.sqrt(K)*tau

def evaluate(f,r,s):
    z=metrics(f,r,s)
    p,a=np.split(f,2)
    def value(t):
        return np.mean(np.logaddexp(0.,-2.*t*np.r_[p,-a]))-np.log(2.)
    res=minimize_scalar(value,bounds=(0.,2.),method='bounded')
    z.update(beta=res.x,calibrated=-res.fun/(s*s),peak=np.max(abs(f)))
    return z

CONFIGS={
  'default':{},
  'zero':dict(sensor=0),
  'no_det':dict(sensor=0,detune=0),
  'static':dict(sensor=0,radial='fixed'),
  'simple':dict(sensor=0,within=False),
  'average':dict(sensor=0,response=False),
  'direct':dict(sensor=0,phase='direct'),
  'raw':dict(sensor=0,radial='raw'),
  'noblur':dict(sensor=0,radius_blur=0.),
  'jac':dict(sensor=0,jacobian=1.),
  'damped':dict(sensor=0,radial_gain=.1),
  'nothermal':dict(sensor=0,clock=1),
  'thermal':dict(sensor=0,thermal=2),
}
def suite(i,seed,n=256):
    y,r,m,K,c,tau,s=pair(i,seed,n)
    rows=[]
    for key in ('layer','local',*CONFIGS):
        t=time.perf_counter()
        if key=='layer':f=shortcut(y,m,tau)
        elif key=='local':f=local(y,m,tau)
        else:f=block.predict(y,m,tau,**CONFIGS[key])
        dt=time.perf_counter()-t
        vals=evaluate(f,r,s);vals.update(seconds=dt)
        rows.append(dict(i=i,m=m,K=K,c=c,n=n,seed=seed,key=key,**vals))
    return rows
def run():
    rows=[]
    for i in range(len(DESIGN)):
        h=suite(i,3000100000+i*1000)
        rows.extend(h)
        save('ends_geo_dev',rows)
        print(i,*DESIGN[i],*[f"{q['key']} {q['gain']:.4f}/{q['beta']:.2f}"for q in h],flush=True)
if __name__=='__main__':run()
