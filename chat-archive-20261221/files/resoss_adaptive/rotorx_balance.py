"""Pool training-history correlations or restore chosen empirical observable moments."""
from rotorx_teacher import *
BALANCE=('pooled','pooled4','moment4','constant4','moment1','last1')
BBASE=('hard','projection','linear')
def empirical(resp,group):
    names,idx,n=np.unique(group,return_inverse=True,return_counts=True)
    assert np.min(n)>1
    def lag(j):
        a=np.mean(resp[:,j:]*resp[:,:-j].conj(),axis=1)
        totals=np.zeros(len(names),complex)
        np.add.at(totals,idx,a)
        pooled=(totals[idx]-a)/(n[idx]-1.)
        return np.clip(abs(pooled),.05,1.)
    c1=lag(1);c4=lag(4)
    D=np.clip((-2./3.)*np.log(c4/c1),0.,.35)
    rho2=np.clip(c1*np.exp(.5*D),.05,.9999)
    return D,rho2
def basis(z,d):
    x,y=unit(d['hist']).transpose(2,0,1)
    velocity=y[:,[-1]]*char(dyn.velocity(y)[:,None]*np.asarray(HORIZONS))
    linked=(y*x.conj()**2).mean(1)[:,None]*unit(d['ref'])**2
    hold=np.broadcast_to(y[:,[-1]],d['ref'].shape)
    return np.stack([z['spec'][:,:,1],velocity,linked,hold],axis=2)
def restore(base,label,y):
    out=np.empty_like(label,dtype=complex);err=0.
    for i in range(base.shape[1]):
        f=base[:,i]
        residual=y[:,i]-label[:,i]
        c=np.linalg.lstsq(f,residual,rcond=1.e-10)[0]
        out[:,i]=label[:,i]+f@c
        err=max(err,float(abs(f.conj().T@(out[:,i]-y[:,i])/len(y)).max()))
    assert err<1.e-8 and np.linalg.norm(out-y)<=np.linalg.norm(label-y)+1.e-8
    return out,err
def make(d,z,light):
    old,aux=labels(d,light)
    p=angles(light,np.full(len(light),aux['rate']),d['frequency'],.2)
    residual=unit(d['hist'][:,:,1])*p[:,:H].conj()**2
    group=np.array([f'{x}/{j}'for x,j in zip(d['ids'],d['sensor'])])
    D,rho2=empirical(residual,group)
    g,K=law(HORIZONS,D,rho2)
    P=projection(g[...,None],K)
    src=p[:,T]**2
    raw=d['target']
    pooled=src*np.einsum('nij,nj->ni',P,raw*src.conj())
    F=basis(z,d)
    output=dict(pooled=pooled)
    stats=dict(pooled_D=D.mean(),pooled_rho2=rho2.mean(),rate=aux['rate'])
    for k,v,Q in [('pooled4',pooled,F),('moment4',old['projection'],F),('constant4',old['constant'],F),
                  ('moment1',old['projection'],F[:,:,:1]),('last1',old['projection'],F[:,:,3:])]:
        output[k],stats['err_'+k]=restore(Q,v,raw)
    for k,v in output.items():
        stats[k+'_high']=abs(v).max()
        stats[k+'_L2']=np.mean(abs(v)**2)
        stats[k+'_gap']=np.mean(abs(v-raw)**2)
    return output,stats
def train_balance(worker=0,total=1):
    d=data('rotor2',True);z=load(file('rotor2'))
    optical=load(LAMP)['samples'].astype(complex).repeat(4,axis=0)
    rows=[];aux=[]
    for f in range(worker,24,total):
        start=time.perf_counter()
        for n in SIZES:
            a,b,c=train_ids(d,f,n)
            tr=cut(z,a);va=cut(z,b)
            y,est=make(cut(d,a),tr,optical[a])
            aux.append(dict(fold=f,n=n,**est))
            for seed in local_seeds(f):
                for k in BALANCE:
                    dest=gate_weight(f,n,k,seed)
                    if dest.exists():model=load(dest)
                    else:
                        t=time.perf_counter()
                        model=fit(tr,y[k],np.ones(a.sum()),va,d['target'][b],np.ones(b.sum()),'half',seed)
                        model.update(fold=f,teacher=k,n=n,seconds=time.perf_counter()-t)
                        archive(dest,model,True)
                    rows.append(dict(fold=f,n=n,teacher=k,seed=seed,valid=float(model['valid']),epoch=int(model['epoch']),
                         reload=float(model['err']),seconds=float(model['seconds'])))
        print(f,len(rows),round(time.perf_counter()-start,1),flush=True)
    write(f'balance_train_{worker}_{total}',rows)
    write(f'balance_params_{worker}_{total}',aux)
def simulate():
    rows=[]
    for group in (5,40):
        n=2560*group
        for D0 in (0.,.01,.05,.2):
            for s in (.02,.1,.35):
                seed=2300700000+round(100000*D0)+1000*group+round(100*s)
                rng=np.random.default_rng(seed)
                y=char(rng.normal(size=(n,H))*np.sqrt(s)+rng.normal(size=(n,H)).cumsum(1)*np.sqrt(D0))
                vc=dyn.variance(y,1);vv=dyn.variance(y,2)
                naive=np.clip(vv-vc,0.,.35)
                pooled,rho2=empirical(y,np.arange(n)//group)
                for key,r in [('single',naive),('pool',pooled)]:
                    a=np.exp(-4.*r)
                    rows.append(dict(n=n,seed=seed,group=group,D=D0,s=s,key=key,mean=r.mean(),
                        rmse=rms((r-D0)[:,None],axis=0)[0],attenuation=a.mean(),truth=np.exp(-4.*D0),
                        err=a.mean()-np.exp(-4.*D0)))
    write('diffusion_check',rows)
if __name__=='__main__':
    if sys.argv[1]=='check':simulate()
    else:train_balance(*map(int,sys.argv[1:]))
