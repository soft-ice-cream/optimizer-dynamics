"""Population projection on integer Fourier characters of A,B observations.

No principal-angle branches are assumed. The Gram system is real, split
into even and odd blocks. Only the prediction returned after evaluating
the analytic risk is optionally clipped to the closed unit disk.
"""
from rotorx_audio_joint import *
@lru_cache(96)
def dictionary(k,m,h,basis):
    n=2*k-2
    I=np.eye(n,dtype=int)
    if basis=='relative':return I[::2]
    if basis=='full':return I
    if basis not in ('wide','dense'):raise KeyError(basis)
    rows=[*I]
    # Include every past transported anchor, the second differences of
    # the target angle and direct trend forecasts with integer exponents.
    B=I[::2];A=I[1::2]
    rows.extend(np.cumsum(B[::-1],axis=0)[1:])
    rows.extend(B[1:]-B[:-1]+m*A[:-1])
    rows.extend(h*B[-1]-j*A[-1]for j in range(m+1))
    rows.extend(j*A[-1]for j in range(2,m+1))
    if basis=='dense':
        for i in range(len(B)):
            rows.extend(B[i]+j*A[i]for j in range(1,m+1))
            rows.extend(B[i]-j*A[i]for j in range(1,m+1))
    out={}
    for row in rows:
        x=np.flatnonzero(row)
        if len(x):
            t=row*np.sign(row[x[0]])
            out[tuple(t)]=t
    return np.stack(list(out.values()))
def gram_block(cross,va,vb):
    # Stable even/odd covariances for any positive semidefinite joint matrix.
    x=np.abs(cross)
    common=.5*np.exp(np.minimum(0.,x-.5*(va+vb)))
    return common*np.expm1(-x)**2,-common*np.sign(cross)*np.expm1(-2.*x)
def model(C,basis,ridge=0.):
    C=np.asarray(C,dtype=float)
    if C.ndim==2:C=C[None]
    F=np.asarray(basis,dtype=float)
    if F.shape[1]!=C.shape[1]-1 or ridge<0:raise ValueError
    K=F@C[:,:-1,:-1]@F.T
    cross=C[:,-1,:-1]@F.T
    v=C[:,-1,-1]
    var=np.diagonal(K,axis1=1,axis2=2)
    means=np.exp(-.5*var)
    c,s=gram_block(K,var[:,:,None],var[:,None,:])
    ac,at=gram_block(cross,var,v[:,None])
    def fit(G,a):
        beta=np.linalg.solve(G+ridge*np.eye(len(F)),a[:,:,None])[:,:,0]
        gain=np.sum(beta*(a+ridge*beta),axis=1)
        return beta,gain
    beta,gc=fit(c,ac);gamma,gs=fit(s,at)
    base=np.exp(-.5*v)-np.sum(means*beta,axis=1)
    risk=-np.expm1(-v)-gc-gs
    if np.min(risk)<-1.e-8:raise ArithmeticError('negative risk')
    return dict(F=F,base=base,beta=beta,gamma=gamma,risk=risk,even=gc,odd=gs)
def infer(raw,p,carrier=1.,clip=True):
    x=raw@p['F'].T
    y=p['base']+np.sum(np.cos(x)*p['beta'],axis=1)+1j*np.sum(np.sin(x)*p['gamma'],axis=1)
    return (bound(y)if clip else y)*carrier
def compare(C,b,k,m,h):
    f=dictionary(k,m,h,b)
    vB,vAB,tail,guarantee=performance(C)
    base=model(C,f)
    return dict(k=k,m=m,h=h,name=b,dimension=len(f)*2+1,risks=base['risk'][0],
                ideal_b=-np.expm1(-vB[0]),ideal_ab=-np.expm1(-vAB[0]),tail=tail[0],
                margin=-np.expm1(-vB[0])-base['risk'][0],principal_guarantee=guarantee[0])
def verify():
    # Compare complex character regression directly to the split real system.
    rng=np.random.default_rng(2311000901)
    rows=[]
    k=12
    for m in (2,3,4):
        for h in HORIZONS:
            for b in ('relative','full','wide','dense'):
                q,d,s=.15,.2,.04
                ax=rng.uniform(.05,.3,size=(3,k+1));ay=rng.uniform(.08,.24,size=(3,k+1))
                C=covariance(k,m,h,ax,ay,q,d,s)
                F=dictionary(k,m,h,b)
                raw=rng.normal(size=(3,C.shape[1]-1))
                p=model(C,F)
                a=np.vstack([F,-F,np.zeros((1,F.shape[1]))])
                K=a@C[:,:-1,:-1]@a.T
                w=np.diagonal(K,axis1=1,axis2=2)
                U=np.exp(K-.5*(w[:,:,None]+w[:,None,:]))
                y=np.exp(C[:,-1,:-1]@a.T-.5*(w+C[:,-1,-1][:,None]))
                beta=np.linalg.solve(U,y[:,:,None])[:,:,0]
                pred=np.sum(char(raw@a.T)*beta,axis=1)
                pred2=infer(raw,p,clip=False)
                risk=1.-np.sum(y*beta,axis=1)
                error=max(abs(pred-pred2).max(),abs(risk-p['risk']).max())
                if error>1.e-8:raise ArithmeticError(error)
                rows.append(dict(m=m,h=h,basis=b,error=error))
    write('audio_character_check',rows)
    print('Fourier linear consistency',max(r['error']for r in rows),flush=True)
def margins():
    from rotorx_audio_joint_check import settings
    rows=[];k=12
    for m in (2,3,4):
        for h in HORIZONS:
            for j,(v,q,d,s)in enumerate(settings()):
                sx=sy=np.full((1,k+1),v)
                for scale in (1.,.1,.01,.001):
                    C=scale*covariance(k,m,h,sx,sy,q,d,s)
                    prev=np.inf
                    for b in ('relative','full','wide','dense'):
                        line=compare(C,b,k,m,h)
                        assert line['risks']<=prev+1.e-9
                        assert line['risks']>=line['ideal_ab']-1.e-9
                        if b=='relative':assert line['margin']<1.e-9
                        prev=line['risks']
                        rows.append(dict(j=j,scale=scale,**line))
    print('full positive',sum(u['margin']>1.e-9 for u in rows if u['name']=='full'),
          'of',len(rows)//4,flush=True)
    write('audio_character_margin',rows)
def simulation():
    from rotorx_audio_joint_check import settings,draw
    rows=[];k=12;n=16384
    for m,h in ((2,1),(2,4),(4,1),(4,8)):
        for j,(v,q,d,s)in enumerate(settings()):
            seed=2311000200+m*100+h*10+j
            rng=np.random.default_rng(seed)
            H0,r,y,z=draw(k,m,h,(v,q,d,s),n,rng)
            x=np.full((1,k+1),v)
            C=covariance(k,m,h,x,x,q,d,s)
            carrier=angular_data(H0,r,m,(h,))[2][:,0]
            for b in ('relative','full','wide'):
                p=model(C,dictionary(k,m,h,b))
                est=infer(wrap(z[:,:-1]),p,carrier,clip=False)
                loss=abs(est-y)**2;projected=abs(bound(est)-y)**2
                if np.max(projected-loss)>1.e-8:raise ArithmeticError
                rows.append(dict(m=m,h=h,j=j,seed=seed,n=n,key=b,analytic=p['risk'][0],raw=loss.mean(),
                                se=loss.std(ddof=1)/np.sqrt(n),clipped=projected.mean(),violations=np.sum(abs(est)>1.)))
    print('max |z|',max(abs((r['raw']-r['analytic'])/r['se'])for r in rows),flush=True)
    write('audio_character_simulation',rows)
if __name__=='__main__':verify();margins();simulation()
