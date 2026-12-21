"""Paired diagnostics on a fresh small development set. No graph labels or test data."""
from common import np,save,record,ROOT
import five_oracle as fo
import five_net as fn
import harmonic_alt as ha
import harmonic_alt_fit as hf
import node_calibration as nc

def products(a,b):
    # R_i = sum_(j != i) s_ij(a) s_ij(b)
    x,u=a
    y,v=b
    n=len(x)
    dot=hf._dot
    R=dot(x@(u.T@v),y)+dot(x@(u.T@y),v)+dot(u@(x.T@v),y)+dot(u@(x.T@y),v)
    R-=4.*dot(x,u)*dot(y,v)
    total=R.sum()
    est=total/(n*(n-1))
    if not np.isclose(est,nc.even_dot(a,b),rtol=1.e-9,atol=1.e-9):
        raise ArithmeticError('Distinct-pair average mismatch.')
    return est,(total-2.*R)/((n-1)*(n-2))

def score(x,truth):
    v,vl=products(x,x)
    c,cl=products(x,truth)
    if min(v,np.min(vl))<=0.:raise ValueError('Zero variance')
    return dict(var=v,cross=c,scale=c/v,signed=c*abs(c)/v),cl*abs(cl)/vl

def se(z):
    return np.sqrt(len(z)-1.)*np.std(z)

def checks():
    g=np.random.default_rng(1360400000)
    n=19
    x,u,v,t=[g.normal(size=(n,k)) for k in (3,3,7,7)]
    total,leave=products((x,u),(v,t))
    a=x@u.T
    b=v@t.T
    y=(a+a.T)*(b+b.T)
    y[np.diag_indices(n)]=0.
    means=np.array([y[np.ix_(idx,idx)].sum()/((n-1)*(n-2)) for i in range(n)
                    for idx in (np.arange(n)!=i,)])
    err=max(abs(total-y.sum()/n/(n-1)),abs(leave-means).max())
    assert err<1.e-12
    return err

def poly(train,d,eps,kernel='linear',energy='raw',raw_target=False,tangent=False):
    a=hf.encoder(train['y'],eps,kernel,energy)
    b=hf.encoder(d['y'],eps,kernel,energy)
    if tangent:
        for z in a,b:
            u=z[:,:2]/np.linalg.norm(z[:,:2],axis=1,keepdims=True)
            z[:,2:4]-=u*hf._dot(u,z[:,2:4])[:,None]
    target=fn.targets(train,eps,not raw_target)
    f=hf.fit(a,target,eps,kernel,energy,'raw',3,.01)
    return hf.apply(b,f)

def candidates(train,d,i,eps):
    y=d['y']
    # Cached development model, trained independently of both new development sets.
    with np.load(ROOT/f'five_net_smooth_{i}.npz',allow_pickle=False) as f:
        net=dict(f)
    assert str(net['task'])=='direct'
    stats=ha.unpack_fit(*ha.fit(y))
    x=fn.from_stats(*stats,ha.N,eps)
    out=fn.forward(x,net)
    orig=fn.forward(fn.extract(y,eps),net)
    err=max(np.max(abs(a-b)) for a,b in zip(out,orig))
    if err>=1.e-8:raise ArithmeticError('Sine fit and network front end differ.')
    print('Replaced network front end, max absolute factor error',err,flush=True)
    yield 'network_on_ols',5,out
    yield 'poly_raw',5,poly(train,d,eps)
    yield 'poly_frame_energy',5,poly(train,d,eps,energy='phase')
    yield 'poly_no_energy',4,poly(train,d,eps,energy='none')
    yield 'poly_tangent_only',4,poly(train,d,eps,tangent=True)
    yield 'poly_raw_target',5,poly(train,d,eps,raw_target=True)
    yield 'poly_end4',5,poly(train,d,eps,kernel='end4')
    yield 'poly_split',5,poly(train,d,eps,kernel='split')
    yield 'poly_gls_energy',5,poly(train,d,eps,energy='gls')
    yield 'limit',5,fo.from_stats(*stats)
    yield 'linear5_limit_readout',5,fo.linear_factors(y,rank=5)
    yield 'pure_bilinear5',5,ha.bilinear(y,eps,5)
    yield 'pure_bilinear192',192,ha.bilinear(y,eps,192)
    yield 'ols_mills',5,ha.finite(y,eps,mode='mills')
    yield 'ols_moment',5,ha.finite(y,eps,mode='linear')
    f=nc.estimate(y,eps)
    # These two have no front-end bottleneck. Only the outgoing factor counts differ.
    z,u=f['z'],f['u']/eps
    yield 'dynamic',192,(nc.column(z),nc.column(u))
    yield 'dynamic_output4',192,(nc.real(z.mean(1)),nc.real(u.sum(1)))

def study():
    rows=[]
    record('harmonic_alt_paircheck',dict(leave_one_out_error=checks()))
    for i,eps in enumerate(hf.EPS):
        trainseed=1360100000+10000*i
        devseed=1360500000+10000*i
        n=4096
        train=nc.singletons(n,trainseed,eps,smoothed=True)
        dev=nc.singletons(n,devseed,eps,smoothed=True)
        truth=dev['sm'],dev['su']/eps
        base=polyref=None
        for key,width,v in candidates(train,dev,i,eps):
            r,q=score(v,truth)
            if base is None:base=r,q
            if key=='poly_raw':polyref=r,q
            gap=r['signed']-base[0]['signed']
            std=se(q-base[1])
            g2,p2=polyref if polyref else base
            rows.append(dict(eps=eps,n=n,seed=devseed,name=key,front=width,**r,
                             node_jackknife_se=se(q),diff_network=gap,diff_network_se=std,
                             diff_raw_poly=(r['signed']-g2['signed'] if polyref else ''),
                             diff_raw_poly_se=(se(q-p2) if polyref else '')))
            print(eps,key,'J %.2f (%.2f) vs net %.2f (%.2f)'%(r['signed'],se(q),gap,std),flush=True)
        save('harmonic_alt_paired_dev',rows)
if __name__=='__main__':study()
