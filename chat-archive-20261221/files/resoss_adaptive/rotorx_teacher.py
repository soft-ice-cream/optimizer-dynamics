"""Complex-valued projection of future training labels. No teacher at inference."""
from rotorx_run import *
from rotorx_teacher_data import LAMP
from rotorx_lamp_check import angles,slope
VARIANTS=('hard','projection','rawclock','flat','linear','refclock','constant')
SIZES=(5,40)
def law(gaps,D,rho2):
    t=np.asarray(gaps,dtype=float)
    D=np.asarray(D,dtype=float)
    rho2=np.asarray(rho2,dtype=float)
    g=np.exp(-.5*D[:,None]*t)
    cov=np.exp(-.5*D[:,None,None]*abs(t[:,None]-t))
    K=rho2[:,None,None]*cov+(1.-rho2[:,None,None])*np.eye(len(t))
    return g,K
def projection(B,K):
    A=np.linalg.solve(K,B)
    N=B.transpose(0,2,1).conj()
    M=A.transpose(0,2,1).conj()
    return B@np.linalg.solve(N@A,M)
def projected(ph,yhist,targets,mode='projection'):
    if mode=='flat':
        v=targets*ph[:,T].conj()**2
        p=np.broadcast_to(np.ones((4,4))*.25,(len(v),4,4))
        return v.mean(1,keepdims=True)*ph[:,T]**2,p
    residual=yhist*ph[:,:H].conj()**2
    v1=dyn.variance(residual,1)
    v2=dyn.variance(residual,2)
    D=np.clip(v2-v1,0.,.35)
    r=np.exp(-.5*np.maximum(.0001,v1-D))
    g,K=law(HORIZONS,D,r)
    B=g[:,:,None]
    if mode=='linear':
        t=(np.asarray(HORIZONS)-3.75)/4.
        B=np.broadcast_to(np.column_stack([np.ones(4),t]),(len(g),4,2))
    P=projection(B,K)
    err=np.max(abs(P@B-B));assert err<1.e-9
    src=ph[:,T]**2
    target=(P@(targets*src.conj())[...,None])[...,0]*src
    return target,P
def labels(d,light,external_rate=None):
    # Input has exactly the training-set rows, grouped by acquisition.
    assert len(light)==len(d['ids'])and light.shape[1]==20
    assert np.array_equal(d['sensor'].reshape(-1,4),np.tile(np.arange(4),(len(light)//4,1)))
    past=d['hist']
    h=unit(past[:,:,1])
    x=past[:,:,0]
    raw=d['target']
    observed=unit(light)
    if external_rate is None:
        ratio,_=slope(x,light[:,:H],d['frequency'],.2)
        grouped=[np.median(ratio[d['ids']==g])for g in np.unique(d['ids'])]
        assert len(grouped)==15
        rate=np.median(grouped)
    else:rate=float(external_rate)
    q=angles(light,np.full(len(light),rate),d['frequency'],.2)
    # Only the queried future references appear here; intervening slots
    # have no effect on this candidate.
    visible=np.ones_like(q)
    visible[:,:H]=unit(x);visible[:,T]=unit(d['ref'])
    speed=predictive(past,d['ref'],2,N=512)['ws']
    constant=char(np.arange(20)*speed[:,None])
    out=dict(hard=raw)
    params=dict(rate=float(rate))
    for key in VARIANTS[1:]:
        light0={'rawclock':observed,'refclock':visible,'constant':constant}.get(key,q)
        out[key],P=projected(light0,h,raw,key)
        label=out[key]
        params[key+'_power']=float(np.mean(abs(label)**2))
        params[key+'_max']=float(abs(label).max())
        params[key+'_R']=float(np.mean(np.trace(P,axis1=1,axis2=2)))
    return out,params
def train_ids(d,f,n):
    a,b,c=partitions(d,f)
    order=np.array([int(q.rsplit('_',1)[1])for q in d['note']])
    select=a&(order<=n)
    assert select.sum()==4*15*n
    assert not np.any(select&(b|c))
    return select,b,c
def gate_weight(f,n,key,seed):
    if n==40 and key=='hard':return weights_file('half',seed,local_name(f))
    return weights_file(key,seed,f'teacher{f}_{n}')
def train(worker=0,total=1):
    d=data('rotor2',True);z=load(file('rotor2'))
    optical=load(LAMP)['samples'].astype(complex).repeat(4,axis=0)
    rows=[];aux=[]
    for f in range(worker,24,total):
        start=time.perf_counter()
        for n in SIZES:
            a,b,c=train_ids(d,f,n)
            y,est=labels(cut(d,a),optical[a])
            aux.append(dict(fold=f,n=n,**est))
            tr=cut(z,a);va=cut(z,b)
            for seed in local_seeds(f):
                for k in VARIANTS:
                    dest=gate_weight(f,n,k,seed)
                    if dest.exists():model=load(dest)
                    else:
                        t=time.perf_counter()
                        model=fit(tr,y[k],np.ones(a.sum()),va,d['target'][b],np.ones(b.sum()),'half',seed)
                        model.update(fold=f,teacher=k,n=n,seconds=time.perf_counter()-t)
                        archive(dest,model,True)
                    assert int(model['seed'])==seed and int(model['fold'])==f
                    rows.append(dict(fold=f,n=n,teacher=k,seed=seed,valid=float(model['valid']),epoch=int(model['epoch']),
                              reload=float(model['err']),seconds=float(model['seconds'])))
        print(f,len(rows),round(time.perf_counter()-start,1),flush=True)
    write(f'teacher_train_{worker}_{total}',rows)
    write(f'teacher_params_{worker}_{total}',aux)
if __name__=='__main__':train(*map(int,sys.argv[1:]))
