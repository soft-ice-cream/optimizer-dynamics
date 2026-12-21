"""Independent held-out scoring with numerical refinement and model export checks."""
from crossdyn_fit import *
from crossdyn_base import correct,reference
import posterior_score as ps
import period_external_posterior_flow as audit
import crossdyn_quadrature as cq
CHECK=['gain_err','pit_err','mean_err','global_jacobian','rk_steps',
       'discrete_vs_continuous','min_jac','roundtrip','eval_seconds']
LABELS=['path','force','dynamic','reduced','joint','trial_joint']
def values(test,law,name,cfg,ref,fine):
    z=test['z'];theta=test['theta'];N0=128
    tic=time.perf_counter()
    err=np.zeros(len(CHECK))
    err[3]=1.;err[6]=1.
    if name=='analytic':
        c=test['features'][:,:2]*np.array([AMP,-AMP**2/3.])
        op='exp'
    elif cfg is None:op=name
    else:
        op=kind(str(cfg['key']))
        c=predict(test['features'],cfg)
    if op in ('mix','grid'):
        if op=='grid':c=np.zeros((len(z),2))
        vals=correct(theta,ref,c)
        check=correct(theta[:N0],fine,c[:N0])
    elif op=='grid144':
        params=cq.grid((3,3,4,4))
        vals=cq.assess(test['obs'],theta,law,params)
        check=cq.score(theta[:N0],cq.likelihood(test['obs'][:N0],law,params),order=96)
    elif op=='flow':
        steps=24
        L=audit.lipschitz(c).max()
        while audit.positivity(L,steps)<.1:
            if steps>=192:raise ArithmeticError('Unstable map')
            steps*=2
        err[3]=audit.positivity(L,steps)
        err[4]=steps
        out=ps.flow_values(z,c,steps=steps,degree=24)
        vals=out[:,:3].copy()
        err[5]=abs(out[:,3]).max();err[6]=out[:,4].min();err[7]=abs(out[:,5]).max()
        check=ps.flow_values(z[:N0],c[:N0],steps=steps*2,degree=64)[:,:3].copy()
        vals[:,2]*=AMP;check[:,2]*=AMP
    elif op=='mdn':
        vals=np.array(ps.mdn_values(z,c)).T
        vals[:,2]*=AMP
        check=vals[:N0]
    elif op=='spline':
        vals=np.array(ps.spline_values(z,c)).T
        check=np.array(ps.spline_values(z[:N0],c[:N0],nodes=48)).T
        vals[:,2]*=AMP;check[:,2]*=AMP
    elif op in ('exp','scale','temp','res'):
        vals=np.array(ps.density_values(z,c,'exp2',AMP,nodes=64)).T
        check=np.array(ps.density_values(z[:N0],c[:N0],'exp2',AMP,nodes=128)).T
        vals[:,2]*=AMP;check[:,2]*=AMP
    else:raise KeyError(op)
    err[:3]=abs(vals[:N0]-check).max(0)
    err[-1]=time.perf_counter()-tic
    if not np.isfinite(vals).all() or not np.isfinite(err).all():
        raise ArithmeticError('Numerical failure')
    if np.max(abs(vals[:,1]-.5))>.500001 or np.max(abs(vals[:,2]))>AMP*1.000001:
        raise ArithmeticError('Invalid posterior')
    return vals,err

def assess(law,u):
    d=load(path(CACHE,law,u))
    assert int(d['seed'])==seed(law,u)
    test=d['test']
    models=restore(law,u)
    assert set(test)=={'z','theta','jac','obs','features','peak'}
    t=time.perf_counter()
    ref=reference(test['obs'],law,test['theta'])
    fine=reference(test['obs'][:128],law,test['theta'][:128],nodes=96)
    seconds=time.perf_counter()-t
    x=ca.working(test['obs'][:256],law)
    assert np.max(abs(x-test['features'][:256]))<1.e-11
    stats=[];loss=[];errors=[];preview=[]
    for name in names(law):
        val,err=values(test,law,name,models.get(name),ref,fine)
        stats.append(ps.metrics(val,test['theta']))
        loss.append(val[:,0]);errors.append(err);preview.append(val[:32])
    results=np.array(stats)
    if law=='rayleigh':
        for name in ('mix:force/int','mix:dynamic/int','mix:reduced/int'):
            j=names(law).index(name)
            if not np.array_equal(results[0],results[j]):raise ArithmeticError('Rayleigh consistency')
    train=select(d['train'],N)
    info=[]
    for key in LABELS:
        score=train[key]/train['jac']
        weak=ca.target(train,key+'/weak')
        integ=ca.integrated(train,key)
        check=ca.integrated(train,key,nodes=128)
        difference=abs(integ-check).max()
        if difference>1.e-7:raise ArithmeticError('Training moment quadrature')
        info.append([np.mean(score**2),np.sum(np.mean(weak**2,0)),np.sum(np.mean(integ**2,0)),
                     np.mean(np.sum((weak-integ)**2,axis=1)),difference])
    baseline=ca.integrated(train,None)
    if np.max(abs(ca.integrated(train,'path')-baseline))>1.e-7:
        raise ArithmeticError('Complete-data posterior identity failed')
    out=dict(law=law,u=u,seed=seed(law,u),names=np.array(names(law)),labels=np.array(LABELS),
             label_stats=np.array(info),stats=results,errors=np.array(errors),preview=np.array(preview),
             cov=np.cov(np.array(loss)),base_seconds=seconds,theta=test['theta'][:32],
             peak=np.array([train['peak'].max(),test['peak'].max()]))
    dump(path(OUTPUTS,law,u),out)
def run():
    missing=0
    for law,u in cases(False):
        if path(OUTPUTS,law,u).exists():continue
        if not path(MODELS,law,u).exists():
            missing+=1
            continue
        t=time.perf_counter()
        assess(law,u)
        print(law,u,round(time.perf_counter()-t,2),flush=True)
    print('missing models',missing,flush=True)
if __name__=='__main__':run()
