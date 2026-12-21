"""Evaluation only. No fitting on the trial responses."""
from rotorx_run import *

def stack_matrix(z):
    _,v,_=context(z,'half')
    return convert(v[:,:,:-1]).astype(np.complex128)
def stack_predict(z,model):
    return bound(np.einsum('bim,im->bi',stack_matrix(z),model['beta']))
def stack_fit(z,y,w,v,t,h):
    c=stack_matrix(z);w=w/w.sum();h=h/h.sum()
    K=np.einsum('nqa,nqb,n->qab',c.conj(),c,w,optimize=True).real
    r=np.einsum('nqa,nq,n->qa',c.conj(),y,w,optimize=True).real
    best=np.inf
    for reg in (1.e-7,1.e-6,1.e-5,1.e-4,1.e-3,1.e-2,1.e-1,.3,1.):
        b=np.linalg.solve(K+reg*np.eye(c.shape[-1]),r[...,None])[...,0]
        f=stack_predict(v,dict(beta=b))
        err=np.dot(h,(abs(f-t)**2).mean(-1))
        if err<best:
            best=err
            ans=dict(beta=b,valid=err,reg=reg)
    return ans
def get_source_stack():
    dest=weights_file('stack',0)
    if not dest.exists():
        a=data('fit2',True);b=data('dev2',True)
        z=load(file('fit2'));v=load(file('dev2'))
        w=weights(a['ids'],a['note']);h=weights(b['ids'],b['note'])
        m=stack_fit(z,a['target'],w,v,b['target'],h)
        archive(dest,m,True)
    return load(dest)
def get_fold_stack(f,z,d):
    dest=weights_file('stack',0,local_name(f))
    if not dest.exists():
        a,b,c=partitions(d,f)
        m=stack_fit(cut(z,a),d['target'][a],np.ones(a.sum()),cut(z,b),d['target'][b],np.ones(b.sum()))
        archive(dest,m,True)
    return load(dest)
def axis(a,v):
    units,code,size=np.unique(a,return_inverse=True,return_counts=True)
    # v: [models, channels, horizons], equal-weight channels within a record.
    arr=np.zeros((len(units),len(v),v.shape[-1]))
    np.add.at(arr,code,v.transpose(1,0,2))
    return units,arr.transpose(1,0,2)/size[None,:,None]
def blank(d,arm):
    token,ii,index=np.unique(d['note'],return_index=True,return_inverse=True)
    assert np.array_equal(d['ids'][ii][index],d['ids'])
    out=dict(ids=d['ids'][ii],records=token,grid=np.array(HORIZONS),order=d['m'],split=arm)
    for k in ('condition','frequency'):
        if k in d:out[k]=d[k][ii]
    return out
def store(out,d,key,loss):
    names,scores=axis(d['note'],np.asarray(loss))
    assert np.array_equal(out['records'],names)
    assert np.isfinite(scores).all()and scores.min()>=0.
    out['risk_'+key]=scores.astype(np.float32)
def transfer(name):
    d=data(name,True)
    u=d['target']
    obs=load(file(name))
    old=load(ORIG/'results'/'scores'/(name+'_main.npz'))
    out=blank(d,'source')
    err=lambda pred:abs(pred-u)**2
    for method in ('hold','velocity','transport','shared_proj','jointgru','proj','selection','wide_cv_clip','blend','raw','aligned','linoss'):
        key='loss_'+method
        if key in old:store(out,d,('archived_raw'if method=='raw'else method),old[key])
    for j,key in enumerate(SPECS):store(out,d,key,[err(obs['spec'][:,:,j])])
    for arm in ARMS:
        for j,part in enumerate(FAMILIES):store(out,d,arm+'_'+part,[err(obs[arm][:,:,j])])
    store(out,d,'stack',[err(stack_predict(obs,get_source_stack()))])
    for key in DEV:
        losses=[];stats=[]
        for s in SOURCE:
            params=load(weights_file(key,s))
            assert int(params['seed'])==s
            pred,prob=infer(obs,params,True)
            losses.append(err(pred))
            if key=='half':stats.append(np.stack([prob[:,:,:20].sum(-1),prob[:,:,20:24].sum(-1),prob[:,:,24:30].sum(-1),prob[:,:,30]],axis=0))
        if stats:
            for k,q in zip(('base','spec','dynamic','zero'),np.mean(stats,axis=0)):
                out['mix_'+k]=axis(d['note'],q[None])[1][0].astype(np.float32)
        store(out,d,key,losses)
    archive(SAVE/(name+'_source.npz'),out,True)
    print('scored',name,'source',flush=True)
def local():
    a=data('rotor2',True)
    train=load(file('rotor2'))
    for m in (2,3,4):
        tag='rotor'+str(m)
        d=data(tag,True);z=load(file(tag))
        assert np.array_equal(d['source'],a['source'])and np.array_equal(d['note'],a['note'])
        out=blank(d,'local')
        shape=d['target'].shape
        risks={k:np.full((1 if k=='stack'else 3,)+shape,np.nan)for k in LOCAL+('stack',)}
        seen=np.zeros(shape[0],int)
        for f in range(24):
            _,_,idx=partitions(d,f)
            seen[idx]+=1
            row=cut(z,idx)
            truth=d['target'][idx]
            risks['stack'][0,idx]=abs(stack_predict(row,get_fold_stack(f,train,a))-truth)**2
            for key in LOCAL:
                for j,s in enumerate(local_seeds(f)):
                    p=load(weights_file(key,s,local_name(f)))
                    assert int(p['fold'])==f and int(p['seed'])==s and str(p['key'])==key
                    risks[key][j,idx]=abs(infer(row,p)-truth)**2
        assert np.all(seen==1)
        for k,l in risks.items():store(out,d,k,l)
        archive(SAVE/(tag+'_local.npz'),out,True)
        print('scored',tag,'local',flush=True)
def direct():
    for name in BENCH:transfer(name)
if __name__=='__main__':{'source':direct,'local':local}[sys.argv[1]]()
