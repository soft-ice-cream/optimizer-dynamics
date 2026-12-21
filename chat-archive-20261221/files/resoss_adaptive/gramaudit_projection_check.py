"""Additional checks of the finite-noise orthogonal chart and nonlinear ranks."""
from common import np,save
from scipy.special import roots_legendre
from period_core import draws
from gram_sensor import gaussian, D0
from gramaudit_anti import Static, clipped, SIG_LO, SIG_HI, mirrored
from gramaudit_aug import correction_rank, derivative, nonlinear_rank, pooled_scale

SEED=3180100000


def flatten(x):
    return np.stack([x.real,x.imag],-1).reshape(-1)


def orthogonal():
    rows=[]
    for m in (1,2,3):
        for both in (0,1):
            for j,(K,la) in enumerate(((4,1.),(12,8.64),(48,1.),(96,.1))):
                seed=SEED+1000*m+100*both+j
                d=draws(1,K,m,seed,clock='shared' if both else 'independent')
                x,u,w,f,rad,tan,off,res=gaussian(d,m,la)
                sign=gaussian(mirrored(d),m,la)
                z=flatten(1j*x[0]*d[5][0])
                W=np.outer(z,z)
                if not both:
                    W[:2,2:]=0.
                    W[2:,:2]=0.
                W+=np.diag(np.repeat(d[2][0]*d[3][0],2))
                S=np.diag(np.repeat(d[6][0]**2,2))
                idx=np.arange(K)
                cov=np.kron(np.eye(K),S)+la/K**2*np.kron(np.minimum.outer(idx,idx),W)
                alpha=(idx-.5*(K-1))/K**1.5
                p=np.kron(alpha,np.eye(4))
                proj=cov@p.T@np.linalg.solve(p@cov@p.T,p)
                resid=flatten(w)-proj@flatten(w)
                e=np.max(abs(resid-flatten(res)))
                zero=np.max(abs(p@resid))
                indep=np.max(abs((cov-proj@cov)@p.T))
                neg=max(np.max(abs(sign[k]+[x,u,w,f,rad,tan,off,res][k])) for k in (2,3,7))
                slope=np.max(abs(p@flatten(w)-flatten(f)))
                parity=np.max(abs(pooled_scale(d)-pooled_scale(mirrored(d))))
                row=dict(m=m,K=K,la=la,shared=both,seed=seed,projection=e,zero=zero,
                         dependence=indep,neg=neg,slope=slope,variance_parity=parity)
                assert max(e,zero,indep,neg,slope,parity)<1.e-9,row
                rows.append(row)
    save('gramaudit_projection',rows)
    print('projection',max(r['projection']for r in rows),'independence',max(r['dependence']for r in rows),flush=True)


def grid(v,q,order):
    # Independent explicit uniform integration, split at support boundaries.
    x,w=roots_legendre(order)
    a,b=SIG_LO,SIG_HI
    points=[a,b]
    for y in (a*a,b*b):
        if q<y and a<np.sqrt((y-q)/v)<b:
            points.append(np.sqrt((y-q)/v))
    points=sorted(points)
    vals=[]
    weights=[]
    for l,r in zip(points,points[1:]):
        vals.append(.5*(r+l)+.5*(r-l)*x)
        weights.append(.5*(r-l)*w/(b-a))
    return np.concatenate(vals),np.concatenate(weights)


def rank_check():
    rows=[]
    order=40
    for m in (1,2,3):
        for K,la in ((12,8.64),(48,.1)):
            seed=SEED+20000+m*100+K
            d0=draws(1,K,m,seed)
            x=(d0[0][0]-1j*d0[1][0])/np.sqrt(2.)
            q0=la*(2.*D0+(d0[5][0]*abs(x))**2)/(6.*K**2)
            for v in ((.15,.85),(.9,1.2),(1.001,.999),(1.,1.),(2.,3.5),(6.,.1)):
                g,h=grid(v[0],q0[0],order)
                r,s=grid(v[1],q0[1],order)
                w=np.outer(h,s).ravel()
                sig=np.column_stack([np.repeat(g,len(r)),np.tile(r,len(g))])
                n=len(sig)
                d=tuple(np.broadcast_to(t,(n,)+t.shape[1:]) for t in d0)
                model=Static(d,m,la)
                V=np.broadcast_to(v,(n,2))
                Q=np.broadcast_to(q0,(n,2))
                variance=sig**2
                weights=variance*(V-1.)
                for version in ('linear','nonlinear'):
                    if version=='nonlinear':
                        A,B=nonlinear_rank(model,sig,Q,V,2)
                    else:
                        A,B=correction_rank(model,sig,Q,V)
                    C,E=A.copy(),B.copy()
                    denA,denB=abs(A),abs(B)
                    for l in (0,1):
                        a=variance+Q
                        if l==1 and version=='nonlinear':
                            a[:,0]=clipped(variance[:,0]*V[:,0]+Q[:,0])
                        da,db=derivative(model,variance,a,l)
                        C-=weights[:,l,None,None]*da
                        E-=weights[:,l,None]*db
                        denA+=abs(weights[:,l,None,None]*da)
                        denB+=abs(weights[:,l,None]*db)
                    measure=lambda a,v:np.linalg.norm(w@a.reshape(n,-1))/(1.+np.linalg.norm(w@v.reshape(n,-1)))
                    aa,bb=measure(C,denA),measure(E,denB)
                    row=dict(seed=seed,m=m,K=K,la=la,order=order,v0=v[0],v1=v[1],
                             kind=version,gram=aa,rhs=bb)
                    assert max(aa,bb)<1.e-8,row
                    rows.append(row)
    save('gramaudit_nonlinear_ranks',rows)
    print('ranks',max(r['gram']for r in rows),max(r['rhs']for r in rows),flush=True)


if __name__=='__main__':
    orthogonal()
    rank_check()
