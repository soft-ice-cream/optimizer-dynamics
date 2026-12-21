"""Direct joint least-squares, individual products, and white-reference checks."""
from rotorx_block import *
from rotorx_pair import gaussian
def direct_bounds():
    rows=[]
    h=8;m=2
    for mode in ('point','arbitrary'):
        p=layout(m,h,mode)
        for g in (2,3,4):
            z=joint(m,g,h,mode)
            S=p['signal'].toarray()
            P=np.vstack([p['proper'].toarray(),p['pseudo'].toarray()])
            c=g*(g-1)*cross_size(p,h)
            dim=len(P)
            X=np.block([[np.kron(np.eye(g),S),np.zeros((g*len(S),dim))],
                        [np.tile(P,(1,g)),np.eye(dim)]])
            D=np.sqrt(np.r_[np.tile(p['df'],g),c])
            Y=np.arange(g,dtype=float);Y=Y-Y.mean()
            coefs=np.array([np.ones(g)/g,np.eye(g)[0],Y])
            f=np.column_stack([np.r_[np.kron(v,p['f']),np.zeros(dim)]for v in coefs])
            allw=np.linalg.lstsq(X*D[None,:],f,rcond=1.e-11)[0]*D[:,None]
            for d,w in zip(coefs,allw.T):
                a=(d[:,None]-d.mean())*z['w0'][None,:]+d.mean()*z['w'][None,:]
                target=np.r_[a.ravel(),-P@a.sum(0)]
                err=max(np.max(abs(w-target)),abs(np.sum((w/D)**2)-2.*lower(m,g,d,np.eye(1),np.eye(1),h,mode)))
                if err>1.e-8:raise ArithmeticError(('block bound',err))
                rows.append(dict(m=m,H=h,mode=mode,g=g,mean=d.mean(),norm=d@d,error=err))
    write('block_direct',rows)
def individual():
    rows=[]
    rng=np.random.default_rng(2317400000)
    for m in (2,3,4):
        g=4;h=H
        x=gaussian(rng,(g,h,2));y=gaussian(rng,(g,h,3))
        cx=.4;cy=.75
        a=dyads(x,y)
        # Direct loops over every valid start and sensor pair.
        V=[]
        for flip in (True,False):
            dy=[]
            for lag in range(1-h,h):
                u=np.array([np.array([np.outer(x[i,t+lag],y[i,t].conj()if flip else y[i,t])
                    for t in origins(h,lag)]).mean(0)for i in range(g)])
                dy.append(u)
            V.append(np.stack(dy,axis=-1))
        V=np.stack(V,axis=1)
        f=a[:,:,:6]+1j*a[:,:,6:]
        err=np.max(abs(f-V.reshape(g,2,6,2*h-1)))
        p=layout(m,h);z=joint(m,g,h)
        result=labels(x,y,m,g,(cx,cy),details=True)
        def raw(w):
            t=np.zeros(g)
            for alpha,(l,k,d,start,stop)in zip(w,p['rows']):
                for i in range(start,stop):
                    j=i+d
                    A=np.sum(x[:,i+l]*x[:,i].conj(),1)-cx*int(l==0)
                    B=np.sum(y[:,j+k]*y[:,j].conj(),1)-cy*int(k==0)
                    t+=alpha/(stop-start)*(A*B.conj()).real
            return t
        def bias(w):
            q=0.
            for j,(key,name)in enumerate((('proper','noise'),('pseudo','improper'))):
                for alpha,(r,s)in zip(p[key]@w,p[name]):
                    if abs(alpha)<1.e-13:continue
                    for i in range(g):
                        for k in range(g):
                            if i==k:continue
                            q+=alpha*np.sum(V[i,j,:,:,h-1+r]*V[k,j,:,:,h-1+s].conj()).real/(g*(g-1.))
            return q
        t0=raw(z['w0']);tg=raw(z['w']);u=bias(z['w'])
        estimate=t0+(tg-t0).mean()-u
        err=max(err,max(abs(estimate-result['optimal'])),max(abs(tg-u-result['fixed_u'])),
                max(abs(t0-bias(z['w0'])-result['signal_u'])))
        if err>1.e-8:raise ArithmeticError(('evaluation',m,err))
        rows.append(dict(m=m,g=g,H=h,error=err))
    write('block_individual',rows)
def sky(n=16384):
    out=[]
    for m in (2,3,4):
        for g in (2,4):
            seed=2317400100+10*m+g;rng=np.random.default_rng(seed)
            dx,dy=.7,1.2
            a=[]
            for sl in parts(n,128):
                k=(sl.stop-sl.start)*g
                x=gaussian(rng,(k,H,1))*np.sqrt(dx)
                y=gaussian(rng,(k,H,1))*np.sqrt(dy)
                v=labels(x,y,m,g,(dx,dy))
                a.append(groups(v['optimal'],g))
            data=np.concatenate(a)
            for name,d in (('mean',np.ones(g)/g),('individual',np.eye(g)[0]),('difference',np.eye(g)[0]-np.eye(g)[1])):
                z=data@d
                ref=lower(m,g,d,np.array([[dx]]),np.array([[dy]]))
                second=np.mean(z*z)
                se=np.std(z*z,ddof=1)/np.sqrt(n)
                out.append(dict(m=m,g=g,label=name,n=n,seed=seed,reference=ref,observed=second,
                        ratio=second/ref,se=se,z=(second-ref)/se))
            print('null',m,g,max(abs(t['z'])for t in out),flush=True)
    write('block_null',out)
    if max(abs(t['z'])for t in out)>5.:raise ArithmeticError('block reference')
def population(n=16384,g=4):
    # The calibrated records have the same two cross-noise moments,
    # deliberately different signal powers, drifts and angular diffusions.
    # A constant rotation per record then preserves every within-order
    # Gram matrix while destroying the common cross moment.
    rows=[]
    for m in (2,3,4):
        seed=2317400200+m
        rng=np.random.default_rng(seed)
        z=joint(m,g)
        sigma=.85
        f=np.zeros((2,2*H-1))
        f[0,np.array([-1,1])+H-1]=.42/np.sqrt(2.)
        f[1,np.array([1,2*m-1])+H-1]=1./np.sqrt(2.)
        f*=sigma**2
        bias=lambda K:np.einsum('ia,iab,ib->',f,K,f)
        b0=bias(z['K0']);bg=bias(z['K'])
        data=[];maximum=0.
        for sl in parts(n,128):
            k=(sl.stop-sl.start)*g
            u=rng.uniform(-1.,1.,k)
            v=.035*(1.+.5*u);w=.09*(1.-.3*u);c=.7*u*np.sqrt(v*w)
            p=1.+.6*u;r=1.-.2*u
            target=p*r*np.exp(-m*v-w)*np.expm1(c)
            a=rng.normal(size=(k,H));b=rng.normal(size=a.shape)
            drift=rng.uniform(-1.6,1.6,(k,1))
            def phase(q):return char(rng.uniform(-np.pi,np.pi,(k,1))+np.cumsum(q,axis=1))
            x=np.sqrt(p[:,None])*phase(drift+np.sqrt(v[:,None])*a)
            y=np.sqrt(r[:,None])*phase(m*drift+(c/np.sqrt(v))[:,None]*a+np.sqrt(w-c*c/v)[:,None]*b)
            e=gaussian(rng,(k,3*H-2))
            at=lambda d:e[:,H-1+d:2*H-1+d]
            x+=sigma*(at(0)+(.15+.08*u[:,None])*gaussian(rng,(k,H)))
            y+=sigma*((at(1)+at(2*m-1)).conj()+.42*(at(-1)+at(1)))/np.sqrt(2.)
            x=x[...,None];y=y[...,None]
            rotated=y*char(rng.uniform(-np.pi,np.pi,(k,1,1)))
            ref=(sigma**2,sigma**2*(1.+.42**2))
            X=features(x,ref[0]);Y=features(y,ref[1])
            maximum=max(maximum,abs(features(rotated,ref[1])-Y).max())
            t0=apply(X,Y,z['W0']);tg=apply(X,Y,z['W'])
            base=t0+repeated(groups(tg-t0,g).mean(1),g)
            a=base-corrections(dyads(x,y),z['K'],g)['u']
            bad=base-corrections(dyads(x,rotated),z['K'],g)['u']
            data.append(dict(raw=t0,shared=a,rotated=bad,true=target,u=u))
        rec=mixed(data)
        for mode,coef in (('mean',np.ones(n*g)),('slope',rec['u'])):
            for key,theory in (('raw',b0),('shared',0.),('rotated',bg)):
                discrepancy=groups(coef*(rec[key]-rec['true']-theory),g).mean(1)
                se=discrepancy.std(ddof=1)/np.sqrt(n)
                paired=groups(coef*(rec[key]-rec['shared']),g).mean(1)
                rows.append(dict(m=m,g=g,n=n,seed=seed,key=key,mode=mode,coefficient=theory,
                                 mean_weight=np.mean(coef),paired=paired.mean(),
                                 paired_se=paired.std(ddof=1)/np.sqrt(n),
                                 target=np.mean(rec['true']*coef),observed=np.mean(rec[key]*coef),
                                 difference=discrepancy.mean(),se=se,z=discrepancy.mean()/se,gram=maximum))
        print('population',m,b0,bg,maximum,max(abs(t['z'])for t in rows),flush=True)
    write('block_population',rows)
    if max(abs(t['z'])for t in rows)>5. or max(t['gram']for t in rows)>1.e-10:
        raise ArithmeticError('shared covariance')
if __name__=='__main__':direct_bounds();individual();sky();population()
