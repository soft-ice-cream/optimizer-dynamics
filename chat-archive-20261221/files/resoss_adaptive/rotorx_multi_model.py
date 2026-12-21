"""Matched-set neural gates and grouped out-of-domain fits for four transducers."""
from rotorx_multi_pre import *
from rotorx_run import partitions
from rotorx_model import fit,infer
from rotorx_pre import pack,convert
from scipy.special import expit
NAIVE=('own','other','mean','principal','joint','vote','velocity','poly0','poly1','poly2','power0','power1','power2')
BASIC=('base','weak','half','strong','matrix','hybrid','only_x','only_y')
STATIC=(*('naive_'+k for k in NAIVE),*BASIC)
CANDIDATES=('simple','pool','brown','brown_sensor','jitter','direct')
SCALES=np.array([.00003,.0001,.0003,.001,.003,.01])
PHYSICAL=('brown','brown_sensor','brown_band','brown_reverse','jitter','jitter_sensor','jitter_band','jitter_reverse','last')
def fold_rows(d):
    raw=data('rotor2')
    for f,held in enumerate(np.unique(raw['ids'])):
        a,b,c=partitions(raw,f)
        if not np.all(a.reshape(-1,4)==a[::4,None])or not np.all(b.reshape(-1,4)==b[::4,None]):raise ArithmeticError
        use=d['ids']==held
        for key in ('ids','condition','frequency','source','note'):
            if set(d[key][use])&set(raw[key][a|b]):raise AssertionError((key,held))
        yield f,a[::4],b[::4],use
def directions(z,seconds):
    r=seconds/.2;f=z['base']
    return dict(**{k:z[k]*r for k in PHYSICAL},average=(z['brown']-z['jitter']/6.)*r,
        integrated=z['integrated']*r**3,brown_const=z['brown'],jitter_const=z['jitter'],
        scale=f,confidence=f*(1.-abs(f)**2),temperature=z['temperature'])
def scalar_fit(z,y,sel):
    out={}
    f=z['base'][sel]
    for key,v in directions(z,.2).items():
        u=v[sel]
        num=np.mean((u.conj()*(y[sel]-f)).real)
        den=np.mean(abs(u)**2)
        coef=num/den if den>1.e-18 else 0.
        if key not in ('scale','temperature','confidence'):coef=max(0.,coef)
        out[key]=coef
    return out
def matrix(z):
    return np.concatenate([z['rawpred'],np.stack([z[k]for k in STATIC],axis=-1)],axis=-1)
def scale_bank(z,k,seconds):
    q=SCALES*seconds/.2
    return bound(z['base'][...,None]+q*z[k][...,None])
def align(d,z):
    seq=d['hist']
    n,s,q=z['anchor'].shape
    h=np.asarray(HORIZONS[:q])
    phases=unit(seq)
    x=phases[:,:,:,0]
    speed=np.angle(np.mean(x[:,:,1:]*x[:,:,:-1].conj(),axis=(1,2)))
    w=char(-speed[:,None,None,None]*(I-H+1)[None,None,:,None]*np.array([1.,d['m']]))
    raw=phases*w*phases[:,:,[-1],:].conj()
    strength=np.log(np.maximum(abs(seq)/np.maximum(rms(seq,2)[:,:,None,:],1.e-20),.005)).clip(-4.,3.)
    # No joint query feature combines information from different forecast gaps.
    a=np.concatenate([pack(raw).reshape(n,s,-1),strength.reshape(n,s,-1)],axis=-1)
    a=np.broadcast_to(a[:,:,None,:],(n,s,q,a.shape[-1]))
    u=unit(d['ref'])*x[:,:,[-1]].conj()*char(-speed[:,None,None]*h)
    query=pack(u)
    return np.concatenate([a,query],axis=-1)
def build(d,z,seconds,allmodels=True):
    local=z['local'];n,s,q,_=local.shape
    raw=align(d,z)
    # Gates receive common data summaries, irrespective of their readout.
    static=np.stack([z[k]for k in ('base','matrix','half','only_x','only_y','naive_joint','naive_poly1','naive_vote')],axis=-1)
    diagnostic=np.concatenate([abs(static),pack(static*z['anchor'].conj()[...,None]).reshape(n,s,q,-1)],axis=-1)
    ctx=np.concatenate([local,diagnostic,raw],axis=-1)
    pooled=(ctx.sum(1,keepdims=True)-ctx)/(s-1)
    context=np.concatenate([ctx,pooled],axis=-1).astype('f')
    out={'context':context,'pred':matrix(z).astype('F'),'anchor':z['anchor'].astype('F')}
    for k in ('brown','jitter','brown_sensor'):
        out[k]=scale_bank(z,k,seconds).astype('F')
    return out
def tensors(z,k):
    dynamic=z[k]if k in ('brown','brown_sensor','jitter')else z['brown']
    forecast=z['pred']
    n,s,q,r=forecast.shape
    values=np.concatenate([forecast,dynamic,np.zeros_like(dynamic[:,:,:,:1])],axis=-1)
    mask=np.ones(values.shape[-1],bool)
    if k=='simple':mask[20+len(NAIVE):-1]=False
    elif k=='pool':mask[r:-1]=False
    elif k=='direct':
        # A circular output basis permits a direct learned direction and shrinkage.
        # It never exposes the calibrated candidate values to this readout.
        basis=char(2.*np.pi*np.arange(values.shape[-1]-1)/(values.shape[-1]-1))
        values[...,:-1]=z['anchor'][...,None]*basis
    elif k not in ('brown','brown_sensor','jitter'):raise KeyError
    return z['context'].reshape(n*s,q,-1),pack(values.reshape(n*s,q,-1)).astype('f'),mask
def deploy(z,model):
    n,s,q=z['anchor'].shape
    return infer(z,model,context_fn=tensors).reshape(n,s,q)
def subset(d,sel):return {k:v[sel]for k,v in d.items()}
def network(k,f,seed):return WEIGHT/f'multi_{f}_{k}_{seed}.npz'
def seeds(f):return tuple(2312100000+100*f+j for j in range(3))
def stack_fit(x,y,a,b):
    X=x[a].reshape(-1,4,x.shape[-1]).astype(complex)
    Y=y[a].reshape(-1,4)
    K=np.einsum('ihk,ihl->hkl',X.conj(),X).real/len(X)
    U=np.einsum('ihk,ih->hk',X.conj(),Y).real/len(X)
    loss=np.inf
    for p in (1.e-7,1.e-6,1.e-5,1.e-4,1.e-3,1.e-2,.1,1.):
        beta=np.linalg.solve(K+np.eye(X.shape[-1])*p,U[:,:,None])[:,:,0]
        pred=stack_predict(x[b],beta)
        e=np.mean(abs(pred-y[b])**2)
        if e<loss:
            loss=e;best=dict(ridge=beta,penalty=p,risk=e)
    return best
def stack_predict(x,beta):return bound(np.einsum('nshk,hk->nsh',x,beta[:x.shape[2]]))
def fitmodels(worker=0,total=1):
    d,z=retrieve('rotor',2)
    assert np.array_equal(data('rotor2')['note'][::4],d['note'])
    y=records('rotor',2,True)['target']
    x=build(d,z,.2)
    y0=y.reshape(-1,4)
    rows=[];terms=[];ordinary=[]
    for f,a,b,tst in fold_rows(d):
        if f%total!=worker:continue
        start=time.perf_counter()
        w=scalar_fit(z,y,a)
        for key,v in w.items():terms.append(dict(fold=f,name=key,q=v))
        for label,X in [('simple',x['pred']),('brown',np.concatenate([x['pred'],x['brown']],axis=-1))]:
            model=stack_fit(X,y,a,b)
            archive(network('ridge_'+label,f,0),model,True)
            ordinary.append(dict(fold=f,key=label,penalty=model['penalty'],risk=model['risk']))
        t=subset(x,a);v=subset(x,b)
        YA=y[a].reshape(-1,4);YB=y[b].reshape(-1,4)
        for seed in seeds(f):
            for k in CANDIDATES:
                dest=network(k,f,seed)
                if dest.exists():p=load(dest)
                else:
                    t0=time.perf_counter()
                    p=fit(t,YA,np.ones(len(YA)),v,YB,np.ones(len(YB)),k,seed,steps=20,context_fn=tensors)
                    p.update(fold=f,seconds=time.perf_counter()-t0)
                    archive(dest,p,True)
                rows.append(dict(fold=f,seed=seed,key=k,epoch=int(p['epoch']),loss=float(p['valid']),
                     seconds=float(p['seconds']),error=float(p['err'])))
        print(f,'elapsed',round(time.perf_counter()-start,2),flush=True)
        write(f'multi_train_{worker}_{total}',rows)
        write(f'multi_scalar_{worker}_{total}',terms)
        write(f'multi_stack_{worker}_{total}',ordinary)
if __name__=='__main__':fitmodels(*map(int,sys.argv[1:]))
