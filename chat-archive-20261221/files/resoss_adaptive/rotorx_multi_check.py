"""Independent multi-sensor calculations, always without query responses."""
from rotorx_multi import *
from rotorx_multi_diagnostic import histories
def basis_paths(t,name):
    head,_,kind=name.partition('_')
    if head=='last':
        B=np.zeros((1,H+1));B[0,-1]=1.
    else:
        eig,vec=np.linalg.eigh(covariance(t,head))
        sel=eig>1.e-9
        B=vec[:,sel].T*np.sqrt(eig[sel,None])
    K=np.ones((1,8))
    if kind=='sensor':K=np.hstack([np.eye(4),np.eye(4)])
    if kind=='band':K=np.kron(np.eye(2),np.ones((1,4)))
    if kind=='reverse':K[:,4:]=-1.
    return (K[:,None,:,None]*B[None,:,None,:]).reshape(len(B)*len(K),8,H+1)
def explicit(X,R,m,h,N,q,kind='brown',ridge=.08):
    t=H-1+h
    x,y=check_inputs(X,R,m,h)
    assert len(x)==1
    B=basis_paths(t,kind)
    nodes=np.vstack([B,-B])*np.sqrt(q*len(B))
    pol=2.*np.pi*np.arange(N)[:,None]/N*np.r_[I,t]
    coeff=np.concatenate([np.ones(4),np.full(4,m)])
    grid=char(-coeff[:,None,None]*pol[None,:,:])
    both=np.concatenate([x[0],y[0]])
    n=np.r_[np.full(4,H+1),np.full(4,H)]
    out=[]
    for sl in parts(len(nodes),12):
        angles=coeff[None,:,None]*nodes[sl]
        v=both[None,:,:]*char(-angles)
        z=np.einsum('bsl,sil->bsi',v,grid)
        power=abs(z)**2
        ell=-(np.log(n[None,:,None]+ridge-power)*n[None,:,None]).sum(1)
        top=grid[4:,:,-1].conj()[None,:,:]*char(angles[:,4:,-1,None])
        phase=top*angular(power[:,4:],ridge)*z[:,4:]
        out.append((ell,phase))
    val,pred=[np.concatenate(k)for k in zip(*out)]
    return (softmax(val.ravel()).reshape(len(nodes),1,N)*pred).sum((0,2))
def finitecheck():
    rng=np.random.default_rng(2312000101)
    rows=[]
    for m,h in ((2,1),(4,8)):
        X=char(rng.normal(size=(1,4,H,2))*.35)
        R=char(rng.normal(size=(1,4))*.25)
        N=256
        g=predict(X,R,m,h,N=N,limit=1.e6)
        b=explicit(X,R,m,h,N,0.)
        err=max(abs(b-g['base'][0]))
        assert err<1.e-9
        for kind in ('brown','jitter','integrated','speed','last','brown_sensor','brown_band',
                     'brown_reverse','jitter_sensor','jitter_band','jitter_reverse'):
            q=1.e-8 if kind!='integrated'else 1.e-10
            a=explicit(X,R,m,h,N,q,kind)
            c=explicit(X,R,m,h,N,2.*q,kind)
            direct=(4.*a-c-3.*b)/(2.*q)
            error=abs(g[kind][0]-direct)
            rel=max(error/(1.+abs(direct)))
            rows.append(dict(m=m,h=h,kernel=kind,q=q,base=err,relative=rel,absolute=max(error),
                             peak=max(abs(direct))))
            if rel>.002:raise ArithmeticError((rows[-1],g[kind][0],direct))
    write('multi_derivative',rows)
    print('direct derivatives',max(r['relative']for r in rows),flush=True)
def marginal():
    rows=[];rng=np.random.default_rng(2312000102)
    norm=H+.08
    for p in (1,2,4):
        # A complex inverse-Wishart diagonal is an inverse gamma because
        # the Schur complement projects one normal column off the others.
        a=H-p+1
        raw=(rng.normal(size=(32768,H,p))+1j*rng.normal(size=(32768,H,p)))/np.sqrt(2.)
        den=1./np.linalg.inv(raw.transpose(0,2,1).conj()@raw)[:,0,0].real
        if abs(den.mean()-a)>5.*np.sqrt(a/len(raw)):raise ArithmeticError
        for r in (.5,4.,9.,11.9,12.):
            z=(rng.normal(size=len(raw))+1j*rng.normal(size=len(raw)))/np.sqrt(2.)
            y=np.sqrt(r)/norm+z*np.sqrt((1.+1./norm)*(1.-r/norm)/den)
            est=unit(y).real
            val=sensor_table(.08,p)(r)*np.sqrt(r)
            zscore=(est.mean()-val)*np.sqrt(len(raw))/est.std(ddof=1)
            if abs(zscore)>4.5:raise ArithmeticError((p,r,zscore))
            rows.append(dict(p=p,n=len(raw),power=r,shape=a,empirical_shape=den.mean(),
                              actual=est.mean(),analytic=val,zscore=zscore))
    write('multi_marginal',rows)
    print('marginal |z|',max(abs(r['zscore'])for r in rows),flush=True)
def repeat():
    d=data('rotor2')
    ids=np.arange(0,1200,23)
    rng=np.random.default_rng(2312000103)
    rows=[]
    for m in (2,3,4):
        a=data('rotor'+str(m))
        x=a['hist'].reshape(-1,4,H,2)[ids]
        r=a['ref'].reshape(-1,4,4)[ids]
        U=char(rng.normal(size=(len(ids),4,1,2)))*rng.lognormal(size=(len(ids),4,1,2))
        index=np.array([2,0,3,1])
        for j,h in ((0,1),(3,8)):
            t=time.perf_counter()
            f=reliable(x,r[:,:,j],m,h)
            high=predict(x,r[:,:,j],m,h,N=16384,limit=45.,batch=3)
            g=reliable((x*U)[:,index],(r[:,:,j]*U[:,:,0,0])[:,index],m,h)
            rot=unit(U[:,index,0,1])
            for k,p in f.items():
                if p.ndim!=2:continue
                e=abs(g[k]-p[:,index]*rot)
                diff=abs(high[k]-p)
                scale=1.+abs(p)
                err=max(np.max(e/(1.+abs(p[:,index]))),np.max(diff/scale))
                rows.append(dict(m=m,h=h,n=len(ids),key=k,peak=abs(p).max(),
                     refinement=np.mean(f['nodes']>4096),resolution=diff.max(),equivariance=e.max(),relative=err))
                if err>.003:raise ArithmeticError(rows[-1])
            print(m,h,'n',len(ids),'time',round(time.perf_counter()-t,2),'error',
                  max(r0['relative']for r0 in rows),flush=True)
    write('multi_repeat',rows)
if __name__=='__main__':finitecheck();marginal();repeat()
