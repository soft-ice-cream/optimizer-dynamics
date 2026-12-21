"""Matrix-free optimization on the observed response weights.

A leading pair of axes (record, clock) indexes mutually independent systems.
Only the first four coordinates in the final period are unused. All public
routines enforce this constraint even for a supplied unconstrained vector.
"""
from common import np, ROOT, save, record, time

RANK = 1.3**2 / 3.
EPS64 = np.finfo(np.float64).eps


def _col(a):
    return a[..., None, None]


def _dot(a,b):
    return np.einsum('...tu,...tu->...', a,b)


def _ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=b>0.)


def _masked(w):
    v=np.array(w,dtype=np.float64,copy=True)
    v[...,-1,:4]=0.
    return v


def _rhs(x):
    return _masked(x['M'][:,None])


def _start(x,start):
    if isinstance(start,str):
        if start=='zero':
            return np.zeros_like(x['W'],dtype=np.float64)
        if start=='trial':
            return _masked(x['W'])
        raise ValueError('start must be zero, trial, or an array of weights')
    q=_masked(start)
    if q.shape != x['W'].shape:
        raise ValueError('Initialization and W must have the same shape.')
    return q


def matvec(x,w):
    """Apply the constrained K=E^T C E+rho H H^T, without building K."""
    v=np.asarray(w,dtype=np.float64)
    z=np.empty((*v.shape[:-1],v.shape[-1]+4),dtype=np.float64)
    z[...,:4]=v[...,:4]
    z[...,-1,:4]=0.
    z[...,0,4:8]=0.
    z[...,1:,4:8]=v[...,:-1,:4]
    z[...,8:]=v[...,4:]
    d=np.einsum('...ij,...j->...i',x['C'],z)
    out=np.empty_like(v)
    out[...,:-1,:4]=d[...,:-1,:4]+d[...,1:,4:8]
    out[...,-1,:4]=0.
    out[...,4:]=d[...,8:]
    h=x['H'][:,None]
    inner=_dot(z[...,:4],h[...,:4])+_dot(v[...,4:],h[...,4:])
    out+=_col(RANK*inner)*h
    out[...,-1,:4]=0.
    return out


def _diag(x):
    c=np.diagonal(x['C'],axis1=-2,axis2=-1)
    d=np.empty_like(x['W'],dtype=np.float64)
    d[...,:-1,:4]=c[...,:-1,:4]+c[...,1:,4:8]
    d[...,-1,:4]=0.
    d[...,4:]=c[...,8:]
    d+=RANK*x['H'][:,None]**2
    d[...,-1,:4]=1.
    if (d<=0.).any():
        raise np.linalg.LinAlgError('Non-positive diagonal on a valid coordinate.')
    return d


def _blocks(x):
    """K_tt for each period. The final dummy coordinates form an identity block."""
    c=x['C']
    d=np.empty((*x['W'].shape,x['W'].shape[-1]),dtype=np.float64)
    d[...,:4,:4]=c[...,:4,:4]
    d[...,:-1,:4,:4]+=c[...,1:,4:8,4:8]
    d[...,4:,4:]=c[...,8:,8:]
    d[...,:4,4:]=c[...,:4,8:]
    d[...,4:,:4]=c[...,8:,:4]
    h=x['H'][:,None]
    d+=RANK*h[...,None]*h[...,None,:]
    d[...,-1,:4,:]=0.
    d[...,-1,:,:4]=0.
    d[...,-1,:4,:4]=np.eye(4)
    return d


def _chol_solve(L,r):
    """Batched forward and backward substitutions, reusing the same Cholesky factor."""
    v=np.empty_like(r,dtype=np.float64)
    for j in range(L.shape[-1]):
        q=np.einsum('...i,...i->...',L[...,j,:j],v[...,:j]) if j else 0.
        v[...,j]=(r[...,j]-q)/L[...,j,j]
    for j in range(L.shape[-1]-1,-1,-1):
        q=np.einsum('...i,...i->...',L[...,j+1:,j],v[...,j+1:]) if j+1<L.shape[-1] else 0.
        v[...,j]=(v[...,j]-q)/L[...,j,j]
    return v


def preconditioner(x,pre='diag'):
    """Prepare an SPD preconditioner once for repeated applications."""
    if pre=='none':
        return lambda r:r
    if pre=='diag':
        d=_diag(x)
        return lambda r:r/d
    if pre=='block':
        L=np.linalg.cholesky(_blocks(x))
        return lambda r:_chol_solve(L,r)
    raise ValueError('pre must be none, diag, or block')


def _steps(steps):
    if isinstance(steps,(int,np.integer)):
        steps=(steps,)
    steps=tuple(steps)
    if not steps or any(not isinstance(i,(int,np.integer)) or i<0 for i in steps):
        raise ValueError('steps must give nonnegative integer checkpoints')
    return {int(i) for i in steps}


def _krylov(x,steps,pre,start,augment=False):
    want=_steps(steps)
    w=_start(x,start)
    rhs=_rhs(x)
    zero=isinstance(start,str) and start=='zero'
    kw=np.zeros_like(w) if zero else matvec(x,w)
    u=None
    if augment and not zero:
        # Correct the magnitude of the trial and search its K-orthogonal complement.
        u=w
        q=_dot(u,kw)
        scale=_col(_ratio(_dot(rhs,u),q))
        w=u*scale
        r=rhs-kw*scale
    else:
        r=rhs-kw
    result={0:w.copy()} if 0 in want else {}
    if max(want)==0:
        return result
    apply=preconditioner(x,pre)

    def condition(v):
        if u is None:
            return apply(v)
        # Q B^{-1} Q^T, Q=I-u(Ku)^T/(u^TKu).
        a=v-kw*_col(_ratio(_dot(u,v),q))
        a=apply(a)
        return a-u*_col(_ratio(_dot(kw,a),q))

    d=condition(r)
    rz=_dot(r,d)
    floor=np.maximum(rz,0.)*1.e-28
    for i in range(1,max(want)+1):
        kd=matvec(x,d)
        den=_dot(d,kd)
        active=(rz>floor)&(den>0.)
        alpha=_col(_ratio(np.where(active,rz,0.),den))
        w+=alpha*d
        r=r-alpha*kd
        if i in want:
            result[i]=w.copy()
        if i==max(want):
            break
        z=condition(r)
        nxt=_dot(r,z)
        live=active&(nxt>floor)
        beta=_col(_ratio(np.where(live,nxt,0.),rz))
        d=z+beta*d
        rz=np.where(live,nxt,0.)
    return result


def pcg(x,steps=(1,2,4,8),pre='diag',start='trial'):
    """Batched preconditioned CG. One K-product per step plus one for a nonzero start."""
    return _krylov(x,steps,pre,start)


def galerkin(x,steps=(1,2,4),pre='diag',start='trial'):
    """Augmented Krylov Galerkin, optimizing the trial coefficient along with all corrections."""
    return _krylov(x,steps,pre,start,augment=True)


def project(x,w0,w1):
    """Minimize physical energy over span(w0,w1) independently per record and clock.

    Two-pass K-orthogonalization avoids subtracting nearly equal Gram determinants.
    A direction at roundoff level relative to the input pair is dropped.
    """
    u,v=_masked(w0),_masked(w1)
    if u.shape!=v.shape:
        raise ValueError('The two directions must have the same shape.')
    rhs=_rhs(x)
    ku=matvec(x,u)
    q=_dot(u,ku)
    alpha=_col(_ratio(_dot(rhs,u),q))
    d=v-u*_col(_ratio(_dot(ku,v),q))
    d-=u*_col(_ratio(_dot(ku,d),q))
    norm2=_dot(d,d)
    drop=norm2 <= (64.*EPS64)**2*_dot(v,v)
    d[drop]=0.
    kd=matvec(x,d)
    beta=_col(_ratio(_dot(rhs-alpha*ku,d),_dot(d,kd)))
    return alpha*u+beta*d


def _synthetic(n,T,d,seed):
    """Independent coordinate assembly with deliberately nonzero invalid entries, for audits only."""
    g=np.random.default_rng(seed)
    C=g.normal(size=(n,2,T,d+4,d+4))
    C=C@C.swapaxes(-1,-2)/(d+4)+.25*np.eye(d+4)
    h=g.normal(size=(n,T,d))
    x=dict(C=C,H=h,M=g.normal(size=h.shape),W=g.normal(size=(n,2,T,d)))
    keep=np.arange(T*d).reshape(T,d)
    keep[-1,:4]=-1
    valid=keep>=0
    E=np.zeros((T,d+4,T*d))
    for t in range(T):
        if t:
            E[t,np.arange(4,8),keep[t-1,:4]]=1.
        if t+1<T:
            E[t,np.arange(4),keep[t,:4]]=1.
        E[t,np.arange(8,d+4),keep[t,4:]]=1.
    E=E[:,:,valid.ravel()]
    A=np.sum(E.swapaxes(-1,-2)@C@E,axis=2)
    H=h[:,valid]
    A+=RANK*(H[:,:,None]*H[:,None,:])[:,None]
    B=x['M'][:,valid][:,None]
    opt=np.zeros_like(x['W'])
    opt[:,:,valid]=np.linalg.solve(A,B[...,None])[...,0]
    return x,A,B,valid,opt


def verify():
    """Check arbitrary period lengths, structural zeros, full solutions, and near-degenerate spans."""
    from response_layer import sa, fast_x, dense_target, quadratic
    g=np.random.default_rng(1000100000)
    errors={}

    def report(key,e):
        errors[key]=max(float(errors.get(key,0.)),float(np.max(np.abs(e))))

    for idx,(T,d) in enumerate(((1,9),(3,7),(12,9),(17,9))):
        x,A,B,valid,opt=_synthetic(3,T,d,1000100100+100*idx)
        v=x['W'].copy()
        u=g.normal(size=v.shape)
        vec=matvec(x,v)
        report('synthetic_operator',vec[:,:,valid]-(A@v[:,:,valid,None])[...,0])
        report('synthetic_padding',vec[:,:,-1,:4])
        report('operator_symmetry',_dot(matvec(x,u),v)-_dot(matvec(x,v),u))
        diag=_diag(x)
        report('valid_diagonal',diag[:,:,valid]-np.diagonal(A,axis1=-2,axis2=-1))
        blocks=_blocks(x)
        for t in range(T):
            index=np.flatnonzero(np.arange(T*d).reshape(T,d)[valid]//d==t)
            keep=np.flatnonzero(valid[t])
            report('time_block',blocks[:,:,t][...,keep,:][...,:,keep]-A[...,index,:][...,:,index])
        v0=_masked(v)
        q=preconditioner(x,'block')(v0)
        report('block_solve',(blocks@q[...,None])[...,0]-v0)
        for pre in ('none','diag','block'):
            for solver in (pcg,galerkin):
                checkpoints=(0,1,2,4,8,16,32,64,192)
                out=solver(x,checkpoints,pre,'trial')
                distances=[]
                for a in out.values():
                    h=a-opt
                    distances.append(_dot(h,matvec(x,h)))
                    report('solver_padding',a[:,:,-1,:4])
                report('nonmonotonic',np.maximum(0.,np.diff(np.stack(distances),axis=0)))
                report('synthetic_solution',out[192]-opt)
                qr=solver(x,(1,2,8),pre,'zero')
                if solver==pcg:
                    zero=qr
                else:
                    report('zero_consistency',qr[8]-zero[8])
                if solver==galerkin:
                    for k,a in out.items():
                        report('trial_orthogonality',_dot(v0,_rhs(x)-matvec(x,a)))
                if solver==pcg:
                    z=preconditioner(x,pre)(_rhs(x)-matvec(x,v0))
                    alpha=_ratio(_dot(z,_rhs(x)-matvec(x,v0)),_dot(z,matvec(x,z)))
                    report('first_step',out[1]-v0-_col(alpha)*z)
        report('proj_optimal',project(x,v,opt)-opt)
        report('proj_zero',project(x,np.zeros_like(v),opt)-opt)
        y=project(x,u,v)
        U=np.stack([u[:,:,valid],v[:,:,valid]],-1)
        Ut=U.swapaxes(-1,-2)
        e=(U@np.linalg.solve(Ut@A@U,Ut@B[...,None]))[...,0]
        report('proj_dense',y[:,:,valid]-e)
        for delta in (0.,1.e-15,1.e-12,1.e-9,1.):
            w1=2.3*v+delta*u
            a=project(x,v,w1)
            resid=matvec(x,a)-_rhs(x)
            report('proj_normal',_dot(resid,_masked(w1)))
            report('proj_normal',_dot(resid,v0))
            dist=_dot(a-opt,matvec(x,a-opt))
            for trial in (v,w1):
                q=_masked(trial)-opt
                report('proj_guard',np.maximum(0.,dist-_dot(q,matvec(x,q))))
        y=x.copy()
        y['M']=np.zeros_like(x['M'])
        y['W']=np.zeros_like(x['W'])
        report('zero_rhs',pcg(y,steps=8,pre='block')[8])
        report('zero_proj',project(y,y['W'],y['W']))
        report('input_modified',v-x['W'])
    for j,eps in enumerate((.06,.015)):
        raw=sa.draw(32,1000110000+1000*j,eps,.5,'on',view='raw')[:,0]
        x=fast_x(raw,eps)
        t=dense_target(x)
        report('oracle_residual',matvec(x,t)-_rhs(x))
        w=x['W']
        report('oracle_quadratic',_dot(w,matvec(x,w))-quadratic(w,x))
        for pre in ('none','diag','block'):
            for solver in (pcg,galerkin):
                a=solver(x,steps=256,pre=pre)[256]
                report('oracle_full_residual',matvec(x,a)-_rhs(x))
                report('oracle_full_weight',a-t)
                report('oracle_full_weight_relative',np.sqrt(_dot(a-t,a-t)/_dot(t,t)))
        a=project(x,w,t)
        report('oracle_projection',a-t)
    record('response_solver_check',errors)
    print(errors,flush=True)
    assert all(v<1.e-8 for v in errors.values()),errors


def _metrics(x,t,w,group,method,start,pre,steps,products):
    from response_layer import quadratic
    e=w-t
    m=_rhs(x)
    info=_dot(m,t)
    de=quadratic(e,x)
    q=quadratic(w,x)
    delta=info+q-2.*_dot(w,m)
    assert np.max(abs(delta-de))<1.e-8
    residual=matvec(x,w)-m
    rel=de/np.maximum(info,1.e-14)
    score=_dot(x['Y'],e)
    denominator=np.prod(t.shape[:2])*(t.shape[-1]*t.shape[-2]-4)
    return dict(case=group,n=len(t),method=method,start=start,pre=pre,steps=steps,products=products,
                energy_ratio=de.sum()/info.sum(),mean_case_ratio=rel.mean(),p90_case_ratio=np.quantile(rel,.9),
                weight_mse=np.sum(e**2)/denominator,relative_square=np.sum(e**2)/np.sum(t**2),
                score_mse=np.mean(score**2),score_scaled_mse=np.mean(score**2/(.04+info)),
                residual_square=np.sum(residual**2)/np.sum(m**2)/t.shape[1],
                avg_optimal=.5*info.mean(),avg_gap=.5*de.mean())


def development():
    from response_layer import sa, make_data, dense_target
    cases=[('half',.06,.5,False),('full',.06,1.,False),('short',.015,1.,False),
           ('stress',.06,1.,True),('off',.06,0.,False)]
    results=[]
    n=512
    for i,(name,eps,lam,stress) in enumerate(cases):
        seed=1001000000+i*10000
        raw=sa.draw(n,seed,eps,lam,'on' if lam else 'off',stress=stress,view='raw')[:,0]
        x=make_data(raw,eps)
        t=dense_target(x)
        assert np.isfinite(t).all()
        results.append(_metrics(x,t,x['W'],name,'trial','trial','none',0,0))
        for start in ('zero','trial'):
            for pre in ('none','diag','block'):
                for method,solver in [('pcg',pcg),('galerkin',galerkin)]:
                    if method=='galerkin' and start=='zero':
                        continue
                    for k,w in solver(x,(0,1,2,4,8,16,32),pre,start).items():
                        if k==0 and (method=='pcg' or pre!='diag'):
                            continue
                        results.append(_metrics(x,t,w,name,method,start,pre,k,k+int(start=='trial')))
        print(name,flush=True)
    save('response_solver_metrics',results)


def verify_information():
    """The optimal projected information equals squared K-norm in a linear trial space."""
    from response_layer import sa, fast_x, dense_target, quadratic
    x=fast_x(sa.draw(64,1004000000,.06,.5,'on',view='raw')[:,0],.06)
    t=dense_target(x)
    m=_rhs(x)
    opt=_dot(t,m)
    rows=[]
    for pre in ('none','diag','block'):
        for name,fun in [('galerkin',galerkin),('pcg',pcg)]:
            for j,w in fun(x,(0,1,2,4,8),pre).items():
                q=_dot(m,w)
                delta=float(abs(q-quadratic(w,x)).max())
                gap=float(abs(opt-q-quadratic(w-t,x)).max())
                p=project(x,x['W'],w)
                projected=float(abs(_dot(m,p)-quadratic(p,x)).max())
                assert projected<1.e-10 and (name!='galerkin' or max(delta,gap)<1.e-10)
                rows.append(dict(pre=pre,key=name,steps=j,scale_err=delta,gap_err=gap,projected=projected))
    save('response_solver_info',rows)


def timing():
    from response_layer import sa, fast_x, dense_target
    n=256
    seed=1003000000
    g=np.random.default_rng(seed+100)
    raw=sa.draw(n,seed,.06,.5,'on',view='raw')[:,0]
    x=fast_x(raw,.06)
    w=x['W']
    z=w+g.normal(size=w.shape)
    r=_rhs(x)-matvec(x,w)
    diag=preconditioner(x,'diag')
    block=preconditioner(x,'block')
    runs={'construct_x':lambda:fast_x(raw,.06), 'matvec':lambda:matvec(x,w),
          'diag_setup':lambda:preconditioner(x,'diag'),'block_setup':lambda:preconditioner(x,'block'),
          'diag_apply':lambda:diag(r),'block_apply':lambda:block(r),'span2':lambda:project(x,w,z),
          'dense':lambda:dense_target(x),'trial_scale':lambda:galerkin(x,steps=0)}
    for solver in (pcg,galerkin):
        for pre in ('none','diag','block'):
            for k in (1,2,4,8):
                runs[f'{solver.__name__}_{pre}_{k}']=lambda fun=solver,p=pre,m=k:fun(x,steps=m,pre=p)
    values=[]
    for j in range(-1,9):
        for key in g.permutation(list(runs)):
            begin=time.perf_counter_ns()
            output=runs[key]()
            elapsed=(time.perf_counter_ns()-begin)*.001/n
            del output
            if j>=0:
                values.append(dict(method=key,rep=j,batch=n,micro=elapsed))
    save('response_solver_timing',values)
    record('response_solver_median',{key:float(np.median([r['micro'] for r in values if r['method']==key]))
                                     for key in runs})


if __name__=='__main__':
    verify()
    verify_information()
    development()
    timing()
