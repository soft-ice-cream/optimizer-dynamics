"""Accuracy and randomized same-backend timing of the physically specified window solver."""
from common import *
import window_fast as wf
import sideband as sb
import platform
import numba as nb
import argparse

CASES_WF=(('half',.06,.5),('full',.06,1.),('short',.015,1.))
def reference(y,eps,lam):
    cells=sb.grid(y,sb.fetch(y,eps),eps,p=5,physical=True)
    return score_ref(cells,lam)
def score_ref(cells,lam):
    # Directly reconstruct the same five sufficient fields used by side_learning.suff.
    lp,a,b=cells.transpose(2,0,1)
    h=np.clip(lp[:,1]-lp[:,0],-14.,14.)
    grid=np.stack([np.column_stack([np.zeros(len(h)),a[:,0],b[:,0]]),
                   np.column_stack([h,a[:,1],b[:,1]])],axis=1)
    return sb.score(grid,lam)
def raw_physical(n,seed,eps,lam,on=True,stress=False):
    # NumPy execution of the original 32-step splitting, without importing any training library.
    p=levels.gen.setup(n,seed,stress)
    p['kappa']=np.random.default_rng(seed+8).uniform(.28,.96,n)*np.random.default_rng(seed+9).choice([-1.,1.],n)*lam*on
    dt=eps/32
    k=.5*dt*p['kappa']
    a=np.exp(-2*dt*p['gamma'])
    force=np.sqrt((1.-a*a)*p['force'])
    x=p['q'].copy();v=p['p'].copy()
    g=np.random.default_rng(seed+1)
    base=np.array([1.,2.])*2*np.pi/32+dt*p['delta'][:,None]*np.array([0.,1.])
    beta=np.sqrt(dt)*p['clock'][:,None]*np.array([1.,2.])
    history=[]
    for j in range(384):
        if j%2==0:history.append(x.sum(1))
        e=g.standard_normal((n,4))
        e[p['shared'],3]=e[p['shared'],2]
        levels.gen.v_kick(v,x,k)
        x,v=levels.gen.rotate(x,v*a+force*e[:,:2],base+beta*e[:,2:])
        levels.gen.v_kick(v,x,k)
    obs=np.stack(history,1).reshape(n,12,16)
    return obs+4*p['sigma'][:,0,None,None]*np.random.default_rng(seed+2).standard_normal(obs.shape)

def check_one(case,y,eps,lam):
    data,bad=wf._fast_fetch(y,eps)
    ref_data=wf._fetch(y,eps)
    reg=~bad
    e=max(abs(a[reg]-b[reg]).max() for a,b in zip(data,ref_data)) if reg.any() else 0.
    true=wf.reference(y,eps);target=score_ref(true,lam)
    obs=wf.cell(y,eps)
    fast=wf.predict(y,eps,lam);jit=wf.predict_compiled(y,eps,lam)
    split=len(y)//2
    mix=np.concatenate([wf.predict(y[:split],eps,lam),wf.predict(y[split:],eps,lam)])
    q,x,b=abs(obs-true).max(axis=(0,1))
    rel=np.max(abs(obs-true)/np.maximum(1.,abs(true)))
    delta=abs(target-fast).max();delta2=abs(target-jit).max()
    diff=abs(mix-fast).max()
    raw=(true[:,1,0]-true[:,0,0])
    row=dict(case=case,n=len(y),eps=eps,lam=lam,fetch=e,log_weight=q,linear=x,quadratic=b,
             scaled_cell=rel,score=delta,compiled=delta2,subset=diff,guarded=int(bad.sum()),
             capped_lo=int((raw<=-14.).sum()),capped_hi=int((raw>=14.).sum()))
    print(case,'abs cell',max(q,x,b),'scores',delta,delta2,'guard',bad.sum(),flush=True)
    assert np.isfinite(obs).all() and np.isfinite(target).all()
    assert rel<2.e-8 and max(delta,delta2,diff)<1.e-8
    return row
def prime():
    y=sb.sa.draw(24,995500000,.06,.5,'on',view='raw')[:,0]
    t=time.perf_counter()
    val=wf.predict(y,.06,.5)
    dt=time.perf_counter()-t
    t=time.perf_counter()
    val2=wf.predict_compiled(y,.06,.5)
    dt2=time.perf_counter()-t
    assert abs(val-val2).max()<1.e-9
    return dt,dt2
def verify():
    stats=[]
    for i,(case,eps,lam) in enumerate(CASES_WF):
        seed=996000000+200000*i
        for name,on,stress in (('off',False,False),('on',True,False),('stress',True,True)):
            y=raw_physical(768,seed,eps,lam,on,stress)
            stats.append(check_one(case+'_'+name,y,eps,lam))
            seed+=20000
        y=sb.sa.draw(256,seed,eps,lam,'triple',view='raw').reshape(-1,12,16)
        stats.append(check_one(case+'_avg',y,eps,lam))
    g=np.random.default_rng(996800000)
    y=g.normal(size=(256,12,16))
    # The radial floor and phase cutoff remain as in the reference.
    z=y.copy();z[::2,3,:]*=1.e-14
    stats.append(check_one('weak_frame',z,.06,.5))
    z=y.copy();z[::2,3,:]=0.
    stats.append(check_one('zero_frame',z,.06,.5))
    tiny=y*1.e-8
    stats.append(check_one('weak_carriers',tiny,.015,1.))
    stats.append(check_one('zero_strength',y,.06,0.))
    save('window_fast_check',stats)

def bench():
    rows=[];summ=[]
    rng=np.random.default_rng(997990000)
    methods={'numpy':reference,'numba':wf.predict,'quadrature':wf.predict_compiled}
    for i,(case,eps,lam) in enumerate(CASES_WF):
        y=raw_physical(2048,997000000+i*200000,eps,lam)
        for batch in ((1,64,2048) if i==0 else (2048,)):
            sub=y[:batch]
            # Prime each call shape. The timed region always begins with raw displacement.
            target=reference(sub,eps,lam)
            for fn in methods.values():
                assert abs(fn(sub,eps,lam)-target).max()<1.e-8
            reps=13
            for rep in range(reps):
                for index,key in enumerate(rng.permutation(tuple(methods))):
                    fn=methods[key]
                    calls=1 if batch>=2048 else (3 if batch>=64 else 30)
                    t=time.perf_counter_ns()
                    for _ in range(calls):pred=fn(sub,eps,lam)
                    dt=(time.perf_counter_ns()-t)/1000./(batch*calls)
                    err=abs(pred-target).max()
                    assert err<1.e-8
                    rows.append(dict(case=case,batch=batch,rep=rep,key=key,where=index,
                                     calls=calls,microseconds=dt,error=err))
            for name in methods:
                v=np.array([r['microseconds'] for r in rows if r['case']==case and r['batch']==batch and r['key']==name])
                assert len(v)==reps
                a,b,c=np.percentile(v,[25.,50.,75.])
                summ.append(dict(case=case,batch=batch,key=name,reps=reps,q25=a,median=b,q75=c))
                print(case,batch,name,round(b,3),flush=True)
    save('window_fast_timing',rows);save('window_fast_summary',summ)
def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','bench','all'],nargs='?',default='all')
    arg=parser.parse_args()
    nb.set_num_threads(1)
    dt,dt2=prime()
    print('first calls',round(dt,2),round(dt2,2),flush=True)
    if arg.action in ('verify','all'):verify()
    if arg.action in ('bench','all'):
        import threadpoolctl
        with threadpoolctl.threadpool_limits(limits=1):
            bench()
            libs=[dict(name=p['internal_api'],threads=p['num_threads']) for p in threadpoolctl.threadpool_info()]
        meta=dict(python=platform.python_version(),numpy=np.__version__,numba=nb.__version__,
                  machine=platform.machine(),processor=platform.processor(),first_call=dt,first_quadrature=dt2,
                  numba_threads=nb.get_num_threads(),libraries=libs,torch_in_modules=('torch' in sys.modules))
        record('window_fast_device',meta)
if __name__=='__main__':run()
