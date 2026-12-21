"""Uniformly hard-scored posterior estimates. Quadrature refinement and sign checks."""
from duo_fit import *
from duo_moments import grid,poly
from scipy.special import softmax
def pick(x,i):return {k:v[i]for k,v in x.items()}
def natural(x,models):
    n=len(x['odd'])
    a=[]
    for k in NAMES:
        if k=='analytic':a.append(np.zeros((n,5)))
        elif k=='direct':a.append(base.output(x,models[k]))
        else:a.append(shared.output(x,models[k]))
    return np.stack(a,axis=1)
def evaluate(x,theta,a,nodes=24):
    # First triangle corresponds to theta2 > theta1. Keep all hard truth.
    n,B=a.shape[:2]
    t,w=grid(nodes,True)
    phi=poly(t)
    stat=np.column_stack([np.ones(len(t)),AMP*t,(t[:,1]>t[:,0])])
    logwt=np.log(w)
    c=base.coeff(shared.prepare(x,24.))
    prior=base.base(c,poly(theta/AMP),False)
    include=(np.asarray(NAMES)!='direct').astype(float)
    lp=np.einsum('nbi,ni->nb',a,poly(theta/AMP))+prior[:,None]*include
    out=np.empty((n,B,4))
    batch=max(2,1550000//(B*len(t)))
    for j in range(0,n,batch):
        i=slice(j,j+batch)
        co=tuple(jj[i]for jj in c)
        h=base.base(co,phi)
        r=a[i]@phi.T
        r+=include[None,:,None]*h[:,None,:]
        r+=logwt
        m=r.max(-1)
        r-=m[:,:,None]
        np.exp(r,out=r)
        agg=r.reshape(-1,len(t))@stat
        agg=agg.reshape(len(r),B,-1)
        out[i,:,0]=lp[i]-m-np.log(agg[:,:,0])
        out[i,:,1:]=agg[:,:,1:]/agg[:,:,:1]
    if not np.isfinite(out).all()or out[:,:,3].min()<-1.e-12 or out[:,:,3].max()>1.+1.e-12:raise ArithmeticError('Bad density')
    return out
def evaluate_case(m,u):
    te=read_data(m,u,False)
    tr=read_data(m,u,True)
    models=load(weights(m,u))
    assert list(models['keys'])==NAMES and int(models['seed'])==seed(m,u)+5000
    x=te['y'];truth=te['theta']
    a=natural(x,models)
    v=evaluate(x,truth,a)
    high=np.maximum(np.linalg.eigvalsh(x['h']).max((1,2))*AMP**2,np.abs(x['s']).max((1,2))*AMP)
    ids=np.unique(np.r_[np.arange(80),np.argsort(high)[-80:],np.argsort(abs(a).max((1,2)))[-48:]])
    fine=evaluate(pick(x,ids),truth[ids],a[ids],nodes=36)
    err=np.max(abs(fine-v[ids]),axis=0)
    # If the initial coarse rule is inaccurate, refine all test outputs.
    order=24
    if err.max()>1.e-6:
        order=36
        v=evaluate(x,truth,a,nodes=order)
        fine=evaluate(pick(x,ids),truth[ids],a[ids],nodes=56)
        err=np.max(abs(fine-v[ids]),axis=0)
    assert err.max()<1.e-6,err.max()
    sign=np.array([-1.,-1.,1.,1.,1.])
    xx=pick(x,ids);xx['odd']=-xx['odd'];xx['s']=-xx['s']
    rev=natural(xx,models)
    parity=abs(rev-a[ids]*sign).max((0,2))
    assert parity.max()<1.e-10
    rows=[];cost=[]
    for j,key in enumerate(NAMES):
        z=base.metrics(v[:,j],truth)
        rows.append(list(z.values()))
        cfg=models.get(key,{})
        if key!='analytic':
            n=int(cfg['n']);label=tr['label_'+str(cfg['key'])][:n]
            m2=(label**2).sum(1).mean()
        else:m2=0.
        cost.append([float(cfg.get('seconds',0.)),int(cfg.get('unique',0)),float(cfg.get('export',0.)),m2])
    # The three raw score energies as an exploratory mechanism check.
    sec=np.array([(tr[k]**2).sum(1).mean()for k in ('score','score_heat','score_raw')])
    dump(result(m,u),dict(m=m,u=u,seed=seed(m,u),names=np.array(NAMES),metrics=np.array(list(z)),
        stat=np.array(rows),cost=np.array(cost),order=order,refined=err,rows=ids,parity=parity,upper=high.max(),
        clipped=(high>24.).sum(),peak=int((tr['peak']>4.).sum()),second=sec,peek=v[:32],
        cov=np.cov(v[:,:,0].T)))
def run(worker=0,total=1):
    assert 0<=worker<total
    for j,(m,u)in enumerate(CASES):
        if j%total!=worker or result(m,u).exists() or not weights(m,u).exists():continue
        t=time.perf_counter()
        evaluate_case(m,u)
        print(m,u,round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
