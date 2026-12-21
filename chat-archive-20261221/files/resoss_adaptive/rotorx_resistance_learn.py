"""Bridge minimum variance at zero signal and low-noise phase estimators."""
from rotorx_resistance import *
import rotorx_graph_learn as model
import rotorx_graph_study as rivals
def panel(x,y,m):
    # Extract all admissible harmonic moments once. For each linear
    # combination record the two coefficients of the reference powers.
    n,h,r=x.shape
    modes=('point','arbitrary','window')
    fields={k:np.zeros((n,3))for k in modes}
    for k in range(1-h,h-2*m+2):
        l=k+2*m-2
        X=product(x,l);Y=product(y,k)
        raw=np.einsum('ni,nj->nij',X,Y.conj()).real
        for key in modes:
            info=network(m,h,key)
            cells=info['cells'];w=info['w']
            select=np.flatnonzero((cells[:,1]==k)&(abs(w)>1.e-14))
            if not len(select):continue
            i,j=cells[select,2:].T
            i=i+min(0,l);j=j+min(0,k)
            fields[key][:,0]+=raw[:,i,j]@w[select]
            if l==0:fields[key][:,1]-=Y[:,j].real@w[select]
            if k==0:fields[key][:,2]-=X[:,i].real@w[select]
    return fields
def observed(x,y,m):
    z=panel(x,y,m)
    extra=model.rivals(x,y,m)
    extra.update(rivals.additional(x,y,m))
    total=lambda r:np.mean(np.sum(abs(r)**2,axis=2),axis=1)
    return dict(**extra,mass=np.column_stack([total(x),total(y)]),
             **{'basis_'+k:r for k,r in z.items()})
def conditional_fit(v,beta,penalty):
    Q=v.T@v/len(v)
    scale=np.maximum(np.diag(Q),1.e-15)
    b=np.linalg.solve(Q+penalty*np.diag(scale),beta)
    return b/(b@beta)
def estimated(v):
    n=len(v['mass']);ids=np.arange(n)%2==0
    get=lambda key:v['basis_'+key]
    out={}
    for k in ('arbitrary','point','window'):
        a=get(k)
        out[k+'_raw']=a[:,0]
        pred=np.zeros(n)
        for test in (ids,~ids):
            w=np.r_[1.,v['mass'][~test].mean(0)]
            pred[test]=a[test]@w
        out[k+'_empirical']=pred
    a=get('arbitrary');b=get('window')
    full=v['full'];u=np.column_stack([a,b])
    d=np.r_[1.,0.,0.,1.,0.,0.]
    terms=dict(reference=(a,d[:3]),compact=(u,d),
             low=(full,np.ones(full.shape[1])),
             bridge=(np.column_stack([u,full]),np.r_[d,np.ones(full.shape[1])]))
    for key,(x,q)in terms.items():
        for suffix,p in (('',.002),('_shrink',.1)):
            pred=np.zeros(n)
            for test in (ids,~ids):
                w=conditional_fit(x[~test],q,p)
                pred[test]=x[test]@w
                if abs(w@q-1.)>1.e-8:raise ArithmeticError('estimated bias')
            out[key+suffix]=pred
    return out
def derive(n,m,q,noise,law,kind,sign,seed):
    rng=np.random.default_rng(seed);parts0=[]
    for sl in parts(n,256):
        u,x,y=model.sample(sl.stop-sl.start,m,rng,q,noise,law,sign,kind)
        a=observed(x,y,m)
        parts0.append(dict(u=u,**a))
    v=mixed(parts0);u=v.pop('u')
    z=estimated(v)
    C=v['response'];pool=v['full']
    z['aggregate_loose']=model.old.crossfit(pool,m,H,'flat_fit')
    z['ordinary_fit']=model.old.crossfit(C,m,H,'ordinary_fit')
    z['physical_fit']=model.old.crossfit(C,m,H,'physical_fit')
    z.update({k:x for k,x in v.items()if x.ndim==1})
    for key,value in z.items():
        if value.shape!=(n,)or not np.isfinite(value).all():raise ArithmeticError(key)
    return u,z
def trial(n,m,q,noise,law,kind,sign,seed,nets=()):
    u,v=derive(n,m,q,noise,law,kind,sign,seed)
    out=model.fit(u,v,kind,nets,seed)
    target=model.truth(model.NODES,q,m,sign,law,kind)
    return {k:model.MASS@((f-target)**2)for k,f in out.items()}
PILOT=(('white',.04,.1,'action'),('white',.04,.4,'action'),('white',.04,.8,'action'),
       ('white',.04,1.2,'action'),('colored',.04,.1,'action'),('colored',.04,.4,'action'),
       ('colored',.04,.8,'action'),('colored',.04,1.2,'action'),('jitter',.04,.4,'mixed'),
       ('window',.04,.4,'mixed'),('improper',.04,.4,'action'))
def verify():
    rows=[]
    rng=np.random.default_rng(2316900000)
    for m in (2,3,4):
        _,x,y=model.sample(32,m,rng,.075,.35,'colored',1,'action')
        v=panel(x,y,m)
        for key,a in v.items():
            b=channels(x,y,m,key)
            direct=moments(x,y,m,key,(.4,.8))
            err=max(abs(a-b).max(),abs(a@np.array([1.,.4,.8])-direct).max())
            if err>1.e-10:raise ArithmeticError('centering')
            rows.append(dict(m=m,key=key,maximum=err))
    write('resistance_panel_check',rows)
def pilot():
    verify()
    rows=[]
    for m in (2,3,4):
        for j,(law,q,noise,kind)in enumerate(PILOT):
            t=time.perf_counter();a=[]
            for i in range(8):
                seed=2316910000+1000*m+50*j+i
                a.append(trial(2048,m,q,noise,law,kind,2*(i%2)-1,seed))
            z={key:np.mean([r[key]for r in a])for key in a[0]}
            for k,v in z.items():rows.append(dict(m=m,case=j,law=law,q=q,noise=noise,kind=kind,key=k,risk=v))
            print(m,j,round(time.perf_counter()-t,1),sorted(z,key=z.get)[:3],
               *[round(z['bridge']/z[k],2)for k in ('aggregate_loose','arbitrary_empirical','zero')],flush=True)
    write('resistance_pilot',rows)
if __name__=='__main__':pilot()
