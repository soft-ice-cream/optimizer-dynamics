"""Independent pilot paths for two-gain inference, before any retraining."""
from common import *
from gainlocal import potential
from gainlocal_integral import posterior
from period_store import load,dump
from period_core import draws,TAU
from posterior_gate import AMP
import twogain_plan as tp
import twogain_net as net
import duo_shared as ds
from duo_net import metrics
from twogain_band import features
from scipy.special import softmax
K=12
CAND={'base':{},'fixed':dict(sensor=0),'no_prior':dict(prior=0),'power':dict(prior=5),
      'element':dict(prior=0,sensor=0,clock=1),'therm':dict(thermal=2),'sensor':dict(sensor=2),
      'clock':dict(clock=4),'uniform':dict(uniform=False),'no_det':dict(cut=0.),
      'no_wrap':dict(wrap=False),'no_jac':dict(jacobian=0.),'no_blur':dict(blur=0.),
      'no_band':dict(band=False),'no_force':dict(response=False),'no_micro':dict(within=False),
      'fixed_r':dict(radial='fixed'),'dense':dict(thermal=2,clock=3,sensor=2,prior=6),
      'medium':dict(thermal=2,clock=3,sensor=1,prior=5),
      'dense0':dict(thermal=2,clock=3,sensor=2,prior=6,wrap=False)}
def paths(m,n,seed,K=K,tau=TAU):
    import duo_physics as ph
    ys=[];ts=[]
    for j in range(0,n,256):
        k=seed+j//256
        d=draws(min(256,n-j),K,m,k)
        t=np.random.default_rng(k+1000).uniform(-AMP,AMP,(len(d[0]),2))
        y=ph.labels(d,m,t,tau,fast=True)[0]
        ys.append(y);ts.append(t)
    return np.concatenate(ys),np.concatenate(ts)
def previous(x):
    w=np.clip(x['p'],1.e-12,1.-1.e-12)
    a=x['h']*AMP**2
    return np.concatenate([np.log(np.stack([1.-w,w],1))[:,:,None],x['s']*AMP,
          a[:,:,0,:],a[:,:,1,1:]],axis=2)
def setup(m,n=8192):
    y,t=paths(m,n,3385000000+1000000*m)
    return y,t
def run(m,n=8192):
    y,t=setup(m,n)
    rows=[];baseline={}
    def test(k,z,tc,u=None,limit=0.):
        start=time.perf_counter()
        val=posterior(z,t,u,limit=limit)
        calc=time.perf_counter()-start
        baseline[k]=val
        row=dict(m=m,n=n,key=k,prepare=tc/n*1.e6,predict=calc/n*1.e6,
                 **metrics(val[:,:4],t))
        rows.append(row)
        print(m,k,round(row['gain'],6),round(row['direction'],5),round(row['acc'],5),
              round(row['prepare'],1),round(row['predict'],1),flush=True)
    def chunks(kw):
        return np.concatenate([potential(y[i:i+256],m,**kw)[0]for i in range(0,n,256)])
    test('warm',chunks({}),0.)
    rows.clear()
    start=time.perf_counter()
    x=ds.prepare(features(y,m),48.)
    z=previous(x)
    test('legacy',z,time.perf_counter()-start)
    cfg=load(tp.model_path(m,0))
    for k in ('light4','rb8','hard8'):
        start=time.perf_counter()
        delta=ds.output(net.features(x,m,True),cfg[k])
        test('prev_'+k,z,time.perf_counter()-start,delta)
        if k=='light4':
            q=net.evaluate({a:b[:128]for a,b in x.items()},t[:128],{k:cfg[k]},True)[k]
            err=abs(q-baseline['prev_'+k][:128,:4]).max()
            print('previous check',err,flush=True)
            assert err<1.e-6
    for k,v in CAND.items():
        start=time.perf_counter()
        z=chunks(v)
        test(k,z,time.perf_counter()-start)
        if k in ('base','medium','dense'):
            test(k+'48',z,0.,limit=48.)
            test(k+'24',z,0.,limit=24.)
        save(f'gainlocal_dev_{m}',rows)
    ref=baseline['prev_light4']
    for r in rows:
        d=baseline[r['key']][:,0]-ref[:,0]
        r.update(delta=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d)))
    save(f'gainlocal_dev_{m}',rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
