"""Cartesian finite-difference and prior-reconstruction checks for sensor charts."""
from common import np,save
from period_core import draws
from gram_sensor import gaussian,mask
from readrisk_core import response
from slowpair import mix,proxy,orbit,sphere
from slowpair_sensor import calibrate,sensors
from gramaudit_orbit import posterior,three
from gramaudit_sigma import (AMP,LO,HI,axis,oriented,tensor,fixed,
                             information,normal_mmse,optimum)


SEED=3180500000


def statics(d):
    return (d[0]-1j*d[1])/np.sqrt(2.),np.column_stack([d[2]*d[3],d[5][:,0]**2,mask(d)])


def real(y):
    return np.concatenate([y.real,y.imag],axis=-1)


def cartesian(x,sigma,c,m,K,la):
    """Construct every matrix directly in the fixed Cartesian frame."""
    z=1j*x*np.array([1.,m])
    e=np.eye(2)
    r=real(z[:,None,:]*e[None,:,:])
    S=(sigma**2)[:,[0,1,0,1],None]*np.eye(4)
    D=c[:,[0,1,0,1],None]*np.eye(4)
    B=np.broadcast_to(np.eye(2),(len(x),2,2)).copy()
    B[:,0,1]=B[:,1,0]=c[:,3]
    C=D+(r.transpose(0,2,1)@B@r)*c[:,2,None,None]
    k=np.arange(K)
    Q=np.sqrt(2./K)*np.cos(np.pi*(k+.5)*k[1:,None]/K)
    W=Q@np.minimum.outer(k,k)@Q.T*(la/K**2)
    offdiag=abs(W-np.diag(np.diag(W))).max()
    assert offdiag<3.e-13
    V=S[:,None,:,:]+np.diag(W)[None,:,None,None]*C[:,None,:,:]
    d=Q@((k-(K-1.)/2.)/K**1.5)
    P=d[None,:,None]*real(response(x,m))[:,None,:]
    return Q,V,P


def metric_ref(x,sigma,c,m,K,la,sine=None):
    Q,V,P=cartesian(x,sigma,c,m,K,la)
    L=np.linalg.cholesky(V)
    def diff(step,k):
        vals=[]
        for sign in (-1.,1.):
            y=sigma.copy()
            y[:,k]*=np.exp(sign*step)
            B=cartesian(x,y,c,m,K,la)[1]
            L0=np.linalg.solve(B,L)
            vals.append(np.einsum('nki,nkij->nkj',P,L0))
        return (vals[1]-vals[0])/(2.*step)
    A=np.stack([(4.*diff(.0001,i)-diff(.0002,i))/3. for i in (0,1)],axis=1)
    A*=AMP/6.
    W=np.einsum('nikd,njkd->nij',A,A)
    if sine is None:return W
    coeff=P/np.tile(sigma**2,(1,2))[:,None,:]
    h=np.einsum('nkij,nki->nkj',L,coeff)*(AMP/3.)/sine
    v=np.sum(h*h,axis=(1,2))
    k=np.einsum('nijk,njk->ni',A,h)
    return W*.5-(W*.5-2.*k[:,:,None]*k[:,None,:])*np.exp(-2.*v)[:,None,None]


def dense(y,x,sigma,c,m,K,la,labels,prob):
    ns,nc=sigma.shape[1],c.shape[1]
    n=len(y)
    Q,V,P=cartesian(np.repeat(x,ns*nc,axis=0),
                    np.repeat(sigma,nc,axis=1).reshape(-1,2),
                    np.tile(c,(1,ns,1)).reshape(-1,4),m,K,la)
    z=np.einsum('jk,nkd->njd',Q,real(y))
    logdet=np.linalg.slogdet(V)[1].sum(1)
    precision=np.linalg.inv(V)
    score=[]
    for u in labels.T:
        delta=AMP*la/np.sqrt(K)*np.repeat(u,ns*nc)
        R=np.repeat(z,ns*nc,axis=0)-P*delta[:,None,None]
        v=logdet+np.einsum('nki,nkij,nkj->n',R,precision,R)
        score.append(-.5*v.reshape(n,ns*nc))
    w=np.stack(score,axis=-1)
    post=np.exp(w-w.max(axis=(1,2),keepdims=True))*prob[:,None,:]
    return (post.sum(1)*labels).sum(1)/post.sum((1,2))


def stats(frame,sigma,c):
    z,w,d,b,r,R=frame
    return np.concatenate([mix.evidence(z,w,d,R,r,a*a,c) for a in sigma.transpose(1,0,2)],1)


def charts(x,s,c,m,K,la):
    return dict(axis=lambda y:axis(x,y,c,m,K,la),oriented=lambda y:oriented(x,y,c,m,K,la),
                local2=lambda y:tensor(y,K,2),local3=lambda y:tensor(y,K,3),
                local4=lambda y:tensor(y,K,4),ordinary=lambda y:fixed(y,3))


def candidates():
    rng=np.random.default_rng(SEED+1)
    rows=[]
    for m in (1,2,3):
        for K in (8,31,64,127,1024,8192):
            # Unrelated to the main simulation, tests only static geometry.
            n=64
            x=np.sqrt(rng.uniform(.45,1.85,(n,2)))*np.exp(2j*np.pi*rng.random((n,2)))
            c=np.column_stack([rng.uniform(.18,.75,(n,2))*rng.uniform(.055,.22,(n,2)),
                               rng.uniform(.5,1.75,n)**2,rng.integers(0,2,n)])
            s=rng.uniform(LO,HI,(n,2))
            v=rng.normal(size=2)
            la=1.
            for name,fun in charts(x,s,c,m,K,la).items():
                pts=fun(s)
                A=np.sort(pts@v,axis=1)
                err=max(abs(np.sort(fun(u)@v,axis=1)-A).max() for u in pts.transpose(1,0,2))
                span=abs(pts-pts[:,:1]).max(axis=(1,2))
                assert np.min(pts)>=LO and np.max(pts)<HI and err<1.e-11
                assert np.max(abs(pts[:,0]-s))<1.e-14
                rows.append(dict(m=m,K=K,name=name,n=n,nodes=pts.shape[1],err=err,
                                 minimum=pts.min(),maximum=pts.max(),singleton=np.mean(span==0.)))
    save('gramaudit_sigma_anchor',rows)
    print('anchor',len(rows),max(v['err']for v in rows),flush=True)


def check():
    rng=np.random.default_rng(SEED+2)
    rows=[]
    for i,(m,K,la) in enumerate(((1,8,.003),(2,15,.5),(3,24,8.64),(1,32,1.),
                                  (3,12,.5),(2,7,.03),(3,49,1.))):
        key=SEED+100+i
        d=draws(6,K,m,key)
        x,c=statics(d)
        s=d[6]
        z=gaussian(d,m,la)[2]
        t=rng.uniform(-1.,1.,len(s))
        err=0.
        for scale in (None,2.):
            w=information(x,s,c,m,K,la,sine=scale)
            m0=metric_ref(x,s,c,m,K,la,sine=scale)
            err=max(err,np.max(abs(m0-w)/(1.+abs(m0))))
            assert err<3.e-9 and np.linalg.eigvalsh(w).min()>-1.e-12
        # Check parent calibration with independent Cartesian cells.
        grid=2+i%3
        nuisance=orbit(c[:,:2],d[5],c[:,3],1,2,2)
        bkey=SEED+200+i
        anchor=sphere(t,np.random.default_rng(bkey))
        labels=np.column_stack([anchor,-anchor])
        p=np.full_like(labels,1./6.)
        info=dict(x=x,proxy=z,V=s*s,t=t,m=m,la=la,D=c[:,:2],v=d[5],shared=c[:,3])
        expected=calibrate(info,bkey,temp=1,speed=2,clock=2,sensor=grid)
        pts=fixed(s,grid)
        check=np.sqrt(sensors(s*s,grid))
        ref=np.stack([np.repeat(check[:,0],grid,axis=1),np.tile(check[:,1],(1,grid))],axis=-1)
        assert abs(pts-ref).max()<1.e-13
        y=proxy(x,z,t,m,la)
        actual=np.column_stack([dense(u,x,pts,nuisance,m,K,la,labels,p) for u in y])
        diff=abs(actual-expected).max()
        assert diff<1.e-10
        frame=mix.frame(z,m,la/K,x=x)
        for name,method in charts(x,s,c,m,K,la).items():
            pts=method(s)
            # A chart chosen with c must reveal c in this comparison.
            prior=c[:,None,:] if name in ('axis','oriented') else nuisance
            nodes,prob=three(t)
            fast=posterior(stats(frame,pts,prior),t,nodes,prob,AMP*la/np.sqrt(K))
            truth=[dense(v,x,pts,prior,m,K,la,u,prob) for v,u in zip(y,(nodes,-nodes))]
            delta=max(abs(f-g).max() for f,g in zip(fast,truth))
            assert delta<1.e-10
            rows.append(dict(m=m,K=K,la=la,seed=key,n=len(s),name=name,
                             metric=err,parent=diff,posterior=delta))
    save('gramaudit_sigma_check',rows)
    print('dense',len(rows),{k:max(v[k]for v in rows)for k in ('metric','parent','posterior')},flush=True)


def binary_check():
    a,r=optimum(2)
    assert abs(a-1.2281411273898375)<1.e-12
    tests=np.linspace(.01,2.8,41)
    p=np.linspace(.001,.499,11)
    assert max(normal_mmse(2,u,weights=np.array([x,1.-x])) for u in tests for x in p)<r


if __name__=='__main__':
    binary_check()
    check()
    candidates()
