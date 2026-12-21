"""Independent checks of dual DCT, reflected charts, H1/H3 and rank bounds."""
from common import np,time,save
from scipy.special import softmax,logsumexp
from period_core import draws
from gram_sensor import gaussian
from gramaudit_sigma_check import statics,cartesian,real
from gramaudit_vector import (chart,proxy,evidence,centered,hermite,transformed,
                              continuous,rule,AMP,mix,angles,six_frame,six)
from slowpair_netgrid import digital
from gainlocal_integral import posterior

KEY=3187800000
NAMES=('binary','triangle','rotate','tensor9','tensor16','frame6')


def make_e(t,s,b,z):
    """Construct p(z) and H(z) for all anchors given one fixed shifted observation."""
    mv=AMP*b*s*t
    I=z[:,[3,4,4,5]].reshape(-1,2,2)
    H=z[:,1:3]
    d=np.einsum('lij,nj->nli',I,mv)
    ll=z[:,0]+np.einsum('ni,nli->nl',mv,H-.5*d)
    return np.concatenate([ll[:,:,None],H-d,np.broadcast_to(z[:,3:],d.shape[:-1]+(3,))],axis=2)


def tensor_rule(n):
    x,w=rule(n)
    return np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2),np.outer(w,w).ravel()


def fixed_points():
    n=14
    t,p=tensor_rule(n)
    grid,w=tensor_rule(3)
    rng=np.random.default_rng(KEY)
    rows=[]
    for i in range(4):
        H=rng.normal(size=(7,2))*(i+1)
        X=rng.normal(size=(7,2,2))
        I=X@X.transpose(0,2,1)+np.eye(2)
        L=rng.normal(size=7)
        z=np.column_stack([L,H,I[:,0,0],I[:,0,1],I[:,1,1]])
        for b in (.002,.3,1.,3.):
            W=AMP*b
            d=.5*W**2*(np.trace(I,axis1=1,axis2=2)+2.*abs(I[:,0,1]))
            def lp(t):
                return L+W*(t@H.T)-.5*W*W*np.einsum('ni,lij,nj->nl',t,I,t)
            ll=logsumexp(lp(t),axis=1)
            den=logsumexp(np.column_stack([ll,ll[::-1]]),axis=1)-np.log(2.)
            pr=softmax(np.log(p)+den)
            exact=softmax(np.log(p)+ll)@t/b
            cond=(t*np.tanh(.5*(ll-ll[::-1]))[:,None])/b
            scale=(L-d)[None,:]-den[:,None]
            def expansion(t,p):
                h=t@H.T
                j=np.einsum('ni,lij,nj->nl',t,I,t)
                D=1.+d+.5*W*W*(h*h-j)
                N=AMP*((1.+d)*h+W*W/6.*(h**3-3.*h*j))
                if p is None:
                    return D,N[:,:,None]*t[:,None,:]
                return p@D,np.einsum('n,nl,nk->lk',p,N,t)
            da,na=expansion(t,None)
            db,nb=expansion(grid,w)
            c=softmax(L-d)
            g=(c@nb)/(c@db)
            corr=cond+np.einsum('nl,nlj->nj',np.exp(scale),(da-db)[:,:,None]*g+nb-na)
            for j,s in enumerate([1.,-1.]):
                e=make_e(t,s,b,z)
                result=hermite(e,t,b)[:,:,j,:]
                err=np.max(abs(np.einsum('n,jni->ji',pr,result)-exact))
                value=np.max(abs(result[-1]-corr))
                err0=np.max(abs(result[0]-cond))
                assert max(err,value,err0)<1.e-10
                rows.append(dict(i=i,seed=KEY,s=s,b=b,count=len(t),
                                 center=err,H3=value,binary=err0,min_D=np.min(da)))
    save('gramaudit_vector_identity',rows)
    print('identity',max(v['center']for v in rows),max(v['H3']for v in rows),flush=True)


def unpack(E):
    return E[:,:,[3,4,4,5]].reshape(E.shape[:2]+(2,2))


def flat(y,x,s,c,m,K,la):
    """Build the full Cartesian covariance of each frequency from min(k,l)."""
    n,M=c.shape[:2]
    y=np.repeat(y,M,axis=0)
    Q,V,P=cartesian(np.repeat(x,M,axis=0),np.repeat(s,M,axis=0),c.reshape(-1,4),m,K,la)
    P=P[:,:,:,None]*np.tile(np.eye(2),(2,1))
    z=Q@real(y)
    u=np.concatenate([z[:,:,:,None],P],axis=-1)
    v=np.linalg.solve(V,u)
    G=np.einsum('nkir,nkis->nrs',u,v)
    l=-.5*(np.linalg.slogdet(V)[1].sum(1)+G[:,0,0])
    return np.column_stack([l,G[:,0,1],G[:,0,2],G[:,1,1],G[:,1,2],G[:,2,2]]).reshape(n,M,6)


def raw(E,x,p,b,s):
    W=AMP*b
    H=E[:,:,1:3]
    I=unpack(E)
    m=s*W*np.einsum('nli,nki->nlk',H,x)
    v=W*W*np.einsum('nlij,nki,nkj->nlk',I,x,x)
    lp=np.log(p)+logsumexp(E[:,:,0,None]+m-.5*v,axis=1)
    return s*np.einsum('ni,nij->nj',softmax(lp,axis=1),x)/b


def physical():
    rows=[]
    n=11
    for K in (12,48):
        for m in (1,2,3):
            for h,la in enumerate((.03,1.,8.64)):
                seed=KEY+100*K+10*m+3*h
                b=la/np.sqrt(K)
                d=draws(n,K,m,seed)
                rng=np.random.default_rng(seed+1)
                t=rng.uniform(-1.,1.,(n,2))
                x,c=statics(d)
                z=gaussian(d,m,la)[2]
                grid=digital(c[:,:2],d[5],c[:,3],2)
                E=evidence(z,m,la,x,d[6]**2,grid)
                exact=flat(z,x,d[6],grid,m,K,la)
                rel=lambda a,b:np.max(abs(a-b)/(1.+abs(b)))
                dr=rng.normal(size=(n,2))
                obs,w,diff,B,r,R=mix.frame(z,m,la/K,x=x)
                partial=mix.evidence(obs,w,diff,R*np.tile(dr,(1,2)),r,d[6]**2,grid)
                score=np.einsum('nli,ni->nl',E[:,:,1:3],dr)
                info=np.einsum('nlij,ni,nj->nl',unpack(E),dr,dr)
                cart=rel(E,exact)
                proj=rel(np.stack([E[:,:,0],score,info],axis=-1),partial)
                y=proxy(x,z,t,m,la)
                branches=[evidence(y[:,u],m,la,x,d[6]**2,grid) for u in (0,1)]
                lp=np.stack(branches,axis=1)*np.array([1.,AMP*b,AMP*b]+[(AMP*b)**2]*3)
                move=rel(lp,transformed(E,t,b))
                signpair=hermite(E,t,b)[0]
                ref=posterior(lp.reshape(2*n,-1,6),n=36)[:,4:6].reshape(n,2,2)/b
                err={k:rel(continuous(E,t,b,k),ref) for k in (10,14,22,34,52)}
                for name in NAMES:
                    q,p=chart(t,name,rng)
                    anchor=np.min(np.max(abs(q-t[:,None,:]),axis=-1),axis=1)
                    mu=np.einsum('nki,nk->ni',q,p)
                    S=np.einsum('nki,nkj,nk->nij',q,q,p)
                    theta=centered(E,t,q,p,b)
                    r=max(rel(theta[:,u],raw(F,q,p,b,1.-2.*u)) for u,F in enumerate(branches))
                    pair=rel(signpair,theta) if name=='binary' else 0.
                    match=np.max(abs(S-np.eye(2)/3.)) if name.startswith('tensor') or name=='frame6' else 0.
                    assert max(cart,proj,move,r,pair,anchor.max(),abs(mu).max(),match)<5.e-9
                    rows.append(dict(seed=seed,K=K,m=m,la=la,n=n,name=name,cart=cart,
                                     projection=proj,shift=move,posterior=r,signpair=pair,
                                     anchor=anchor.max(),mean=abs(mu).max(),match=match,
                                     **{'ref'+str(k):v for k,v in err.items()}))
    save('gramaudit_vector_check',rows)
    print('physical',{k:max(v[k]for v in rows) for k in list(rows[0])[6:]},flush=True)


def covariance():
    seed=KEY+2
    n=150000
    rng=np.random.default_rng(seed)
    t=rng.uniform(-1.,1.,(n,2))
    rows=[]
    for name,v in zip(NAMES,(.4,7./45.,4./45.,0.,0.,0.)):
        q,p=chart(t,name,rng)
        S=np.einsum('nki,nkj,nk->nij',q,q,p)
        m=np.sum((S-np.eye(2)/3.)**2,axis=(1,2))
        projection=np.sum((S-np.eye(2)/3.)*(t[:,:,None]*t[:,None,:]-np.eye(2)/3.),axis=(1,2))
        gap=np.linalg.eigvalsh(S)[:,0]-np.sqrt(2.)*np.linalg.norm(t,axis=1)
        if q.shape[1]<=3:assert gap.max()<1.e-12
        mean=m.mean()
        se=m.std(ddof=1)/np.sqrt(n)
        dot=(projection-m).mean()
        doterr=np.std(projection-m,ddof=1)/np.sqrt(n)
        assert abs(mean-v)<6.*se+1.e-12 and abs(dot)<6.*doterr+1.e-12
        r=np.sum(p*np.exp(.7*q[:,:,0]-.4*q[:,:,1]),axis=1)
        E=np.sinh(.7)*np.sinh(.4)/.28
        assert abs(r.mean()-E)<6.*r.std(ddof=1)/np.sqrt(n)
        rows.append(dict(seed=seed,n=n,name=name,rhs=v,lhs=mean,se=se,dot=dot,dot_se=doterr,
                         gap=gap.max(),moment=r.mean()-E,moment_se=r.std(ddof=1)/np.sqrt(n)))
    save('gramaudit_vector_cov',rows)
    print('covariance',[round(x['lhs'],6)for x in rows],flush=True)


def reuse():
    from duo_physics import labels
    rows=[]
    for m in (1,2,3):
        K=12
        la=8.64
        n=768
        seed=KEY+10+3*m
        d=draws(n,K,m,seed)
        rng=np.random.default_rng(seed+1)
        t=rng.uniform(-1.,1.,(n,2))
        alt=list(d)
        alt[7]=d[7].copy()
        alt[7][:,-1,:,30:]=rng.normal(size=(n,2,2))
        f=lambda d:labels(d,m,AMP*t,la/K,fast=True)[0]
        g=lambda d:gaussian(d,m,la)[2]
        phys=abs(f(d)-f(tuple(alt))).max()
        base=abs(g(d)-g(tuple(alt))).max()
        a=angles(d)
        q,p,v,z=six(t,a[:,0],True)
        mean=np.einsum('nki,nk->ni',v,p)
        var=np.einsum('nki,nkj,nk->nij',v,v,p)-np.eye(3)/3.
        cross=np.einsum('nki,nk,nk->ni',v,q[:,:,0],p)
        frame=max(abs(np.linalg.norm(v,axis=2)-1.).max(),abs(mean).max(),
                  abs(cross).max(),abs(var).max())
        restore=0.
        for k in range(6):
            nodes,p0,v0,axis,r,s=six_frame(q[:,k,0])
            hidden=z if k<3 else z*np.array([1.,-1.,-1.])
            phi=np.arctan2(np.sum(hidden*s,1),np.sum(hidden*r,1))
            q1,p1=six(q[:,k,:],phi)
            if k>=3:q1=np.roll(q1,3,axis=1)
            restore=max(restore,abs(q1-q).max(),abs(p-p1).max())
        assert max(phys,base,frame,restore)<5.e-10
        rows.append(dict(m=m,K=K,la=la,n=n,seed=seed,physical=phys,base=base,
                         frame=frame,restore=restore))
    save('gramaudit_vector_six',rows)
    print('reuse',[(r['physical'],r['base'],r['restore'])for r in rows],flush=True)


def rates():
    n=1536
    seed=KEY+4
    rng=np.random.default_rng(seed)
    t=rng.uniform(-1.,1.,(n,2))
    c=np.array([[[1.,.2],[.2,.8]],[[2.,-.3],[-.3,.6]],[[.8,0.],[0.,1.5]]])
    P=np.array([[.8,-.2],[-.1,1.]])
    z=np.einsum('nij,nj->ni',np.linalg.cholesky(c)[rng.integers(0,len(c),n)],rng.normal(size=(n,2)))
    inv=np.linalg.inv(c)
    I=P.T@inv@P
    H=np.einsum('ndi,ki->knd',P.T@inv,z)
    L=-.5*(np.linalg.slogdet(c)[1]+np.einsum('ki,nij,kj->kn',z,inv,z))
    E=np.concatenate([L[:,:,None],H,np.broadcast_to(I[:,[0,0,1],[0,1,1]],(n,len(c),3))],axis=2)
    groups={name:chart(t,name,rng)for name in NAMES}
    ladder=.32/2.**np.arange(6)
    data=[]
    rates=[]
    for b in ladder:
        dense=continuous(E,t,b,10)
        label={name:centered(E,t,*g,b) for name,g in groups.items()}
        _,label['H1'],label['H3']=hermite(E,t,b)
        for name,q in label.items():
            delta=q-dense
            rms=lambda u:np.sqrt(np.mean(u**2))
            data.append(dict(seed=seed,n=n,b=b,name=name,one=rms(delta[:,0]),pair=rms(delta.mean(1))))
    for name,p in zip(label,(0.,0.,0.,1.,2.,1.,2.,4.)):
        v=[u for u in data if u['name']==name][-3:]
        slope=lambda k:np.polyfit(np.log(ladder[-3:]),np.log([r[k]for r in v]),1)[0]
        one=slope('one')
        both=slope('pair')
        expected=2. if name in ('tensor9','frame6') else p
        assert max(abs(one-p),abs(both-expected))<.05,(name,one,both)
        rates.append(dict(name=name,n=n,seed=seed,single=one,expected=p,pair=both,
                          pair_expected=expected))
    save('gramaudit_vector_rate',data)
    save('gramaudit_vector_slopes',rates)
    print('slopes',[(q['name'],round(q['single'],5),round(q['pair'],5))for q in rates],flush=True)


if __name__=='__main__':
    fixed_points()
    covariance()
    reuse()
    rates()
    physical()
