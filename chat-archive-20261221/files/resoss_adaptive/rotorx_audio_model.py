"""Acoustic training at order two, without any access to the target archive."""
from rotorx_audio_pre import *
import rotorx_model as gates
from rotorx_pre import pack, convert
from scipy.optimize import minimize
NN=('legacy','dynamic','map','frozen','linear','smooth','only','fixed24')
PILOT=2310001001
SEEDS=tuple(range(2310100000,2310100005))
def table(d,name):
    if name not in NN:raise KeyError(name)
    # fixed24 keeps the learned context but replaces all variance models
    # by a single fixed, uniform-mixture marginal-likelihood predictor.
    if name=='fixed24':values=np.repeat(d['dynamic_prior'][:,:,None],24,axis=2)
    else:values=d[name if name in HYPOTHESES else 'dynamic']
    raw=np.concatenate([d['prior'],values,np.zeros_like(values[:,:,:1])],axis=2)
    mask=np.ones(raw.shape[-1],dtype=bool)
    if name=='legacy':mask[20:-1]=False
    if name=='only':mask[:20]=False
    assert len(mask)==45
    return raw,mask
def context(d,name):
    z,mask=table(d,name)
    return d['context'],pack(z).astype('f'),mask
def direct(d,model,details=False):
    return gates.infer(d,model,details,context_fn=context)
def fit_one(a,b,w,c,d,v,name,seed):
    return gates.fit(a,b,w,c,d,v,name,seed,context_fn=context)
def static_predict(d,artifact):
    k=str(artifact['key']);x,mask=table(d,k)
    use=x[:,:,mask][:,:,:-1].astype(complex)
    return dict(solo=use[:,:,int(artifact['single'])],
                convex=bound(np.einsum('ihp,p->ih',use,artifact['coef'])),
                ridge=bound(np.einsum('ihp,hp->ih',use,artifact['ridge'])))
def static_fit(a,b,w,c,d,v,k):
    x,m=table(a,k);z,n=table(c,k)
    assert np.array_equal(m,n)
    x=x[:,:,m][:,:,:-1].astype(complex)
    z=z[:,:,m][:,:,:-1].astype(complex)
    if k!='legacy':offset=20
    else:offset=0
    risk=((abs(z-d[:,:,None])**2).mean(1).T@v)
    selected=offset+np.argmin(risk[offset:])
    cov=np.einsum('nhj,nhk,n->hjk',x.conj(),x,w,optimize=True).real
    cross=np.einsum('nhj,nh,n->hj',x.conj(),b,w,optimize=True).real
    mx=cov.mean(0);u=cross.mean(0)
    fit=minimize(lambda t:(t@mx-2.*u)@t,np.ones(len(u))/len(u),
        jac=lambda t:2.*(mx@t-u),method='SLSQP',bounds=[(0.,1.)]*len(u),
        constraints=[dict(type='ineq',fun=lambda t:1.-t.sum(),jac=lambda t:-np.ones_like(t))],
        options=dict(maxiter=2500,ftol=1.e-12))
    if not fit.success:raise ArithmeticError(fit.message)
    error=np.inf
    for p in np.arange(-7.,1.,1.):
        reg=10.**p
        coef=np.linalg.solve(cov+np.eye(len(u))*reg,cross[:,:,None])[:,:,0]
        guess=bound(np.einsum('nhp,hp->nh',z,coef))
        val=np.dot((abs(d-guess)**2).mean(1),v)
        if val<error:best=coef.copy();lam=reg;error=val
    result=dict(key=k,single=selected,coef=fit.x,ridge=best,lam=lam)
    calls=static_predict(c,result)
    for key,vp in calls.items():result[key+'_risk']=np.dot(np.mean(abs(vp-d)**2,axis=1),v)
    assert abs(result['ridge_risk']-error)<1.e-10
    assert abs(result['solo_risk']-risk[selected])<1.e-10
    return result
def parameters(k,seed):return WEIGHT/f'audio_{k}_{seed}.npz'
def training(name):
    assert name in TRAIN
    tr=sample(name[:-1],int(name[-1]),True)
    w=weights(tr['ids'],tr['note'])
    z=load(file(name))
    assert len(w)==len(z['prior'])
    return z,tr['target'],w
def train(seeds):
    a,b,w=training('fit2');c,d,v=training('dev2')
    rows=[]
    for k in ('legacy',*HYPOTHESES):
        name=parameters(k,0)
        if name.exists():result=load(name)
        else:
            result=static_fit(a,b,w,c,d,v,k)
            archive(name,result,True)
        line=dict(key=k,single=int(result['single']),penalty=float(result['lam']),
              **{key:float(result[key+'_risk'])for key in ('solo','convex','ridge')})
        print(line,flush=True);rows.append(line)
    write('audio_static',rows)
    y=sample('dev',2,True)
    line=[]
    for k in ('dynamic_prior','frozen_prior','map_prior'):
        line.append(dict(key=k,risk=risk(y,c[k])))
    write('audio_simple_dev',line)
    for seed in seeds:
        rows=[]
        for k in NN:
            t=time.perf_counter()
            dest=parameters(k,seed)
            if dest.exists():model=load(dest)
            else:
                model=fit_one(a,b,w,c,d,v,k,seed)
                model.update(seconds=time.perf_counter()-t)
                archive(dest,model,True)
            line=dict(seed=seed,key=k,risk=float(model['valid']),epoch=int(model['epoch']),
                    reload=float(model['err']),seconds=float(model['seconds']))
            print(line,flush=True);rows.append(line)
        write('audio_train_'+str(seed),rows)
if __name__=='__main__':
    if len(sys.argv)==1:train([PILOT])
    elif sys.argv[1]=='final':train(SEEDS)
    else:raise ValueError
