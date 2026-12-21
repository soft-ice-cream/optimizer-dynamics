"""Peer-only sensing. All tuning and neural model selection confined to the training fold."""
from rotorx_drop_pre import *
from rotorx_multi_model import fold_rows,subset
from rotorx_model import fit,infer
from rotorx_pre import pack
BASIC=('hold','last_aligned','constant','transport','ols','spatial0','spatial1','spatial2','spatial3',
       'ar','dmd','wide','cross','reg0','reg1','reg2','diag','trend')
KINDS=('clock','band','reverse','radial','linear','complex')
GRID={k:tuple(k+str(j)for j in range(3))for k in KINDS}
GRID['ou']=tuple('ou'+str(j)for j in range(9))
POOL=(*BASIC,*(v for k in GRID for v in GRID[k]),'ou_band','projection_first','projection_harmonic')
assert len(POOL)==len(set(POOL))==48
READOUTS=('direct','basic','clock','band','radial','complex','ou','full')
def build(z):
    assert set(z)==set(POOL)|{'context','anchor'}
    pred=np.stack([z[k]for k in POOL],axis=-2)
    anchor=z['anchor']
    basic=pred[:,:,:,:len(BASIC),0]
    context=np.concatenate([z['context'],abs(basic),pack(basic*anchor[:,:,:,None].conj()).reshape(*anchor.shape,-1)],axis=-1)
    return dict(pred=pred.astype('F'),context=context.astype('f'),anchor=anchor.astype('F'))
def basis(obs,k):
    n,s,q=obs['anchor'].shape
    p=obs['pred'].copy()
    if k=='direct':
        directions=char(np.arange(len(POOL))*2.*np.pi/len(POOL))
        p[:]=obs['anchor'][...,None,None]*directions[:,None]
        mask=np.ones(len(POOL),bool)
    elif k=='full':mask=np.ones(len(POOL),bool)
    else:
        mask=np.array([name in BASIC or (k in GRID and name in GRID[k])for name in POOL])
    return np.concatenate([p,np.zeros_like(p[:,:,:,:1])],axis=3),np.r_[mask,True]
def context_fn(obs,k):
    n,s,q=obs['anchor'].shape
    p,mask=basis(obs,k)
    return obs['context'].reshape(n*s,q,-1),pack(p[...,0].reshape(n*s,q,-1)).astype('f'),mask
def neural(obs,model):
    key=str(model['key'])
    pred,coeff=infer(obs,model,details=True,context_fn=context_fn)
    p,mask=basis(obs,key)
    w=coeff.reshape(p.shape[:-1])
    forecast=np.einsum('nshk,nshkr->nshr',w,p)
    if abs(forecast[...,0]-pred.reshape(forecast.shape[:-1])).max()>1.e-6:raise ArithmeticError
    return forecast
def ridge_apply(P0,model):
    key=int(model['width'])
    q=P0.shape[2]
    coeff=model['coef'][:q]
    result=np.einsum('nshkr,hkr->nshr',P0[:,:,:,:key],coeff)
    result[...,0]=bound(result[...,0])
    return result
def ridge_fit(P0,target,a,b,width):
    x=P0[:,:,:,:width]
    n,s,q,k,r=x.shape
    tr=x[a].reshape(-1,q,k,r).astype(complex)
    y=target[a].reshape(-1,q,r)
    A=np.einsum('nhkr,nhlr->hrkl',tr.conj(),tr,optimize=True).real/len(y)
    B=np.einsum('nhkr,nhr->hrk',tr.conj(),y,optimize=True).real/len(y)
    best=np.full(2,np.inf);beta=np.zeros((q,k,r));chosen=np.zeros(r)
    for lam in (1.e-7,1.e-6,1.e-5,1.e-4,1.e-3,.01,.1,1.):
        g=np.linalg.solve(A+np.eye(k)*lam,B[...,None])[...,0].transpose(0,2,1)
        p=ridge_apply(x[b],dict(coef=g,width=k))
        score=np.mean(abs(p-target[b])**2,axis=(0,1,2))
        sel=score<best
        beta[:,:,sel]=g[:,:,sel];chosen[sel]=lam;best[sel]=score[sel]
    return dict(width=width,coef=beta,penalty=chosen,error=best)
def weights_path(k,f,seed=0):return WEIGHT/f'drop_{k}_{f}_{seed}.npz'
def replicates(f):return tuple(2314100000+100*f+i for i in range(3))
def run(worker=0,total=1):
    d,z=get('rotor',2)
    target=truth('rotor',2)
    y=np.stack([target['unit'],target['normalized']],axis=-1)
    U=build(z)
    rows=[];chosen=[];linear=[]
    for f,a,b,c in fold_rows(d):
        if f%total!=worker:continue
        t0=time.perf_counter()
        risk=np.mean(abs(U['pred'][a]-y[a][:,:,:,None,:])**2,axis=(0,1,2))
        for label,pool in [('simple',BASIC),('all',POOL),*((k,('trend',*GRID[k]))for k in GRID)]:
            idx=[POOL.index(name)for name in pool]
            one=idx[np.argmin(risk[idx,0])]
            two=idx[np.argmin(risk[idx,1])]
            chosen.append(dict(fold=f,branch=label,phase=POOL[one],value=POOL[two],
                                angle_loss=risk[one,0],coefficient_loss=risk[two,1]))
        for label,width in [('basic',len(BASIC)),('full',len(POOL))]:
            result=ridge_fit(U['pred'],y,a,b,width)
            archive(weights_path('ridge_'+label,f),result,True)
            linear.append(dict(fold=f,key=label,phase=result['error'][0],value=result['error'][1],
                              penalty_phase=result['penalty'][0],penalty_value=result['penalty'][1]))
        train=subset(U,a);dev=subset(U,b)
        yt=y[a,...,0].reshape(-1,4);yv=y[b,...,0].reshape(-1,4)
        for seed in replicates(f):
            for k in READOUTS:
                dest=weights_path(k,f,seed)
                if dest.exists():model=load(dest)
                else:
                    start=time.perf_counter()
                    model=fit(train,yt,np.ones(len(yt)),dev,yv,np.ones(len(yv)),k,seed,steps=20,context_fn=context_fn)
                    model.update(seconds=time.perf_counter()-start,fold=f)
                    archive(dest,model,True)
                rows.append(dict(fold=f,key=k,seed=seed,valid=float(model['valid']),epoch=int(model['epoch']),
                           seconds=float(model['seconds']),reload=float(model['err'])))
        write(f'drop_train_{worker}_{total}',rows)
        write(f'drop_select_{worker}_{total}',chosen)
        write(f'drop_linear_{worker}_{total}',linear)
        print(f,'elapsed',round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
