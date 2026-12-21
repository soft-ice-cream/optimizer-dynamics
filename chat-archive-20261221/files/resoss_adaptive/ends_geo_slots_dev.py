"""Development comparisons for conditional nuisance inference and compression."""
from common import np,time,sys,save,table
from posterior_gate import AMP
from period_core import draws
from ends_geo_dev import DESIGN
from ends_geo_study import predict as analytic
from ends_geo_bound import reward
from ends_geo_pf_certificate import quality
import ends_geo_pf_smooth as bridge
import ends_geo_pf_neural as neural
import ends_geo_slots_solver as solver
import ends_geo_slots_train as net
import ends_geo_slots_diff as diff
import ends_geo_slots_tensor as tensor
import ends_geo_slots_matrix as matrix
from ends_audit_local import predict as local

def measurements(i,n,seed):
    m,K,c=DESIGN[i];tau=c/K
    d=draws(n,K,m,seed)
    t=bridge.bank(d,m,tau,seed+1,sweeps=2,chunk=64)
    return dict(y=t['y'],d=d,smooth=t['label'],hard=t['anchor_sign'],m=m,K=K,c=c,tau=tau)

def baseline(name,t):
    y=t['y'];m=t['m'];tau=t['tau']
    if name=='skip':return analytic('layer',y,m,tau)
    if name in ('local','implicit'):return analytic(name,y,m,tau)
    if name=='cheap':return local(y,m,tau,thermal=1,clock=2,sensor=5)
    if name=='cheap1':return local(y,m,tau,thermal=1,clock=1,sensor=3)
    if name.startswith('analytic'):
        a,b=map(int,name[-2:])
        options={}
        if 'log'in name:options.update(match=False)
        if 'small'in name:options.update(prior=3,sensor=5,velocity=3)
        if 'dense'in name:options.update(prior=7,sensor=14,velocity=8)
        if 'fast'in name:options.update(prior=2,sensor=5,velocity=3,tangent=0.)
        return solver.predict(y,m,tau,thermal=a,clock=b,**options)
    if name.startswith('high'):
        a,b=map(int,name[-2:])
        return solver.high(y,m,tau,thermal=a,clock=b)
    raise KeyError(name)

def train(name,t,seed):
    y=t['y'];m=t['m'];tau=t['tau'];b=np.sqrt(t['K'])*tau
    key=name.split('_')[-1]
    if key=='local' and 'teacher'not in t:t['teacher']=np.tanh(baseline('local',t))
    if name.startswith('net12_'):
        x=neural.extract(y,m,tau)
        r=t['teacher'if key=='local'else key]
        return neural.en.neural(x,np.ones(len(y)),r,b,seed,**neural.CFG)
    args=net.frame(y,m,tau)
    base='assist'in name
    if name.startswith('matrix'):
        use='plain'not in name
        ctx=matrix.setup(args,m,tau,assist=base,weight=use)
        if 'distill'in name:
            T=tensor.project(args,m,tau,weight=use)[0]
        elif 'direct'in name:T=None
        else:T=tensor.truth(args,m,tau,t['d'],weight=use)[0]
        r=None
        if key in ('hard','smooth','local'):
            r=t['teacher'if key=='local'else key]
        return matrix.train(ctx,args,T,seed,teacher=r,assist=base,steps=96,
                            normalized='norm'in name)
    x=net.observed(args,m,baseline=base)
    method='mean'if 'mean'in name else 'precision'
    if not name.startswith(('direct','joint')):
        return net.fit(x,t['d'],seed,method=method,kind='ridge'if 'ridge'in name else'net')
    r=t['teacher'if key=='local'else key]
    balance=.0 if name.startswith('direct')else .05
    if 'light'in name:balance=.01
    if 'heavy'in name:balance=.2
    return diff.fit(x,t['d'],args,m,tau,r,seed,method=method,balance=balance)

def predict(name,v,t):
    y=t['y'];m=t['m'];tau=t['tau']
    if name.startswith('net12_'):
        return neural.en.predict(neural.extract(y,m,tau),v)
    if name.startswith('matrix'):
        return matrix.predict(y,m,tau,v)
    return net.solve(y,m,tau,v,baseline='assist'in name)

BASES=('skip','cheap1','cheap','local','implicit',
       'analytic11','analytic12','analytic21','analytic22','analyticlog11',
       'analyticsmall11','analyticdense11','analyticfast11')
MODELS=('net12_hard','net12_smooth','net12_local',
        'mean','precision','ridge','assist_precision',
        'direct_hard','direct_smooth','direct_local',
        'joint_mean_smooth','joint_smooth','joint_assist_smooth',
        'joint_hard','joint_light_smooth','joint_heavy_smooth',
        'matrix','matrix_plain','matrix_assist','matrix_distill','matrix_smooth',
        'matrix_direct_smooth','matrix_assist_smooth','matrix_hard',
        'matrix_norm','matrix_norm_smooth','matrix_norm_distill')

def dev(i,u,*,n=2048,ntest=1024,small=False):
    seed=3009125000+1000*i+100*u
    m,K,c=DESIGN[i]
    tr=measurements(i,n,seed)
    te=measurements(i,ntest,seed+20)
    ref=baseline('implicit'if c==8.64 else'local',te)
    r=te['smooth'];v=reward(ref,r)
    rows=[]
    def record(name,fit,g,t0):
        us=(time.perf_counter()-t0)*1.e6/ntest
        a=reward(g,r)
        q=quality(g,r)
        raw=reward(g,te['hard'])
        row=dict(i=i,u=u,m=m,K=K,c=c,n=n,ntest=ntest,seed=seed,name=name,
                 fit=fit,us=us,gain=a.mean(),hard=raw.mean(),delta=(a-v).mean(),
                 se=(a-v).std(ddof=1)/np.sqrt(ntest),peak=np.max(abs(g)),
                 **{k:q[k].mean()for k in q})
        if not np.isfinite([t for k,t in row.items()if k!='name']).all():raise ArithmeticError(name)
        rows.append(row)
    for name in BASES+(('high11','high12','high21')if c==8.64 or small else ()):
        t0=time.perf_counter()
        g=baseline(name,te)
        record(name,0.,g,t0)
    for name in MODELS:
        start=time.perf_counter()
        model=train(name,tr,seed+4)
        t0=time.perf_counter()
        g=predict(name,model,te)
        record(name,t0-start,g,t0)
    return rows

def run(*indices):
    a=dev(0,0,n=64,ntest=32,small=True)
    save('ends_geo_slots_dev_check',a)
    print('warmup',len(a),flush=True)
    for i in indices or (0,1,3,5,6,9,12,15):
        start=time.perf_counter()
        rows=dev(i,1)
        save(f'ends_geo_slots_dev_{i}',rows)
        print('dev',i,round(time.perf_counter()-start,1),
              *[(d['name'],float('%.3g'%d['delta']))for d in rows if d['name']in
                ('skip','cheap','net12_smooth','net12_local','mean','precision','analytic11','joint_smooth',
                 'matrix','matrix_distill','matrix_smooth')],
              flush=True)

if __name__=='__main__':
    neural.configure()
    run(*map(int,sys.argv[1:]))
