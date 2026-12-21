"""Finite-window cubic witness from the *nonlinear* microstep simulator.

No evaluation of the true posterior is needed. Its covariance with the
observable cubic is a prior integration-by-parts identity at every K.
Monte Carlo uncertainty for the nonlinear functional uses an influence
approximation. Fixed-reference linear estimates avoid inverse-fit bias.
"""
from common import np, save, time, sys
from readrisk_core import actual, response, context, feature
from period_core import draws
from gramaudit_moments import AMP, terms, contrasts, exact_contrasts, exact_prior
from gramaudit_anti import Static, mirrored, full_moments, clipped
from gramaudit_aug import correction, pooled_scale, nonlinear_rank, D0, law
from gram_fit import inv_floor


SEED = 3188000000
DESIGN = tuple((m,K,la) for la in (.1,1.,.0003) for K in (12,48,192,768,3072)
               for m in (1,3))+((2,192,.1),(2,192,1.))


def cubic(y,m,dy,c):
    x=y.mean(1)
    dx=dy.mean(1)
    fac=np.maximum(1.,abs(x)/1.6)
    active=fac>1.
    dx=dx/fac-x/fac*(x.conj()*dx).real/np.maximum(abs(x)**2,1.e-12)*active
    x=x/fac
    s=.25*np.mean(abs(np.diff(y,axis=1))**2,axis=1)
    ds=.5*np.mean((np.diff(y,axis=1).conj()*np.diff(dy,axis=1)).real,axis=1)
    ds=ds*(s==clipped(s))
    s=clipped(s)
    h=np.einsum('nki,k->ni',y-y.mean(1,keepdims=True),c)
    dh=np.einsum('nki,k->ni',dy-dy.mean(1,keepdims=True),c)
    f=response(x,m)
    term=x[:,0].conj()**(m-1)*dx[:,1]
    if m>1:
        term+=(m-1)*x[:,0].conj()**(m-2)*dx[:,0].conj()*x[:,1]
    df=1j*m*2.**(-.5*(m+1))*np.column_stack([term,x[:,0]**(m-1)*dx[:,0]])
    g=(h.conj()*f).real/s
    dg=((h.conj()*df+dh.conj()*f).real-g*ds)/s
    return g.sum(1),dg.sum(1)


def block(m,K,la,key,n):
    d=draws(n,K,m,key)
    t=np.random.default_rng(key+1).uniform(-1.,1.,n)
    a,g,b,h=contrasts(K)
    C,H,L,J,W=exact_contrasts(K)
    joint=[]
    for sample in (d,mirrored(d)):
        y,dy=actual(sample,m,AMP*t,la/K)[:2]
        Z,dZ=feature(y,m,dy)
        g3,dg3=cubic(y,m,dy,g)
        A,X,U,R=correction(sample,m,la,t)
        S,T=full_moments(Z,dZ,K,la,t)
        left=AMP*.5*(1.-t*t)*np.sqrt(K)/la*dg3
        right=g3[:,None]*Z
        joint.append((S-A-X,T-U-R,left,right,S,T))
    S,T,D,G,rawS,rawT=(.5*(x+y) for x,y in zip(*joint))
    model=Static(d,m,la)
    q=la*(2.*D0+(d[5]*abs(model.x))**2)/(6.*K**2)
    V=pooled_scale(d)
    A,U=nonlinear_rank(model,d[6],q,V)
    S-=A
    T-=U
    # A one-column signed Gram for the process cross moment. 
    # The observable white noises of slope and cubic are orthogonal.
    from gram_sensor import gaussian
    x,u,z,f=gaussian(d,m,la)[:4]
    h3=np.einsum('nki,k->ni',z,g)
    s=d[6]**2
    den=clipped(s*V)
    M=response(model.x,m)/den
    g1=(M.conj()*f).real.sum(1)
    g3=(M.conj()*h3).real.sum(1)
    F=context(model.x,den)
    model.C=0.
    model.H=la*J
    expected=model.H0(s,den)[0][:,:,0]
    h_static=model.H0(s,s)[0][:,:,0]
    shift=nonlinear_rank(model,d[6],np.zeros_like(s),V)[0][:,:,0]
    target=la*J*terms(m)[1][:,0]
    Gc=G-(F*(g1*g3)[:,None]-expected)-(h_static-target)-shift
    assert np.isfinite(S).all() and np.isfinite(T).all() and np.isfinite(Gc).all()
    return dict(S=S,T=T,D=D,G=Gc,rawG=G,rawS=rawS,rawT=rawT)


def one(i,m,K,la,n):
    count=min(128,max(1,8192//K))
    key=SEED+15000*i
    assert key+3*((n+count-1)//count)<key+15000 and key+15000<=3188500000
    data=[block(m,K,la,key+3*j,min(count,n-low)) for j,low in enumerate(range(0,n,count))]
    d={k:np.concatenate([q[k]for q in data])for k in data[0]}
    J=exact_contrasts(K)[3]
    I,U=terms(m)
    M0,B0=exact_prior(K,m,la)
    ref=law(K,m,la)[0]
    out=[]
    for p in (1,5):
        A=d['S'][:,:p,:p]
        B=d['T'][:,:p]
        D=d['D']
        G=d['G'][:,:p]
        v0=np.linalg.solve(M0[:p,:p],B0[:p])
        P,hit,emin=inv_floor(A.mean(0),ref[:p,:p])
        v=P@B.mean(0)
        nominal=-la*J*v0@U[:p,0]
        limit=-la*(-1./16800.)*np.linalg.solve(I[:p,:p]+la*.1*U[:p,:p],AMP*I[:p,0]/3.)@U[:p,0]
        cross=0.
        for j in (0,1):
            z=(np.arange(n)%2)==j
            r=inv_floor(A[z].mean(0),ref[:p,:p])[0]@B[z].mean(0)
            cross+=.5*(D[~z].mean()-G[~z].mean(0)@r)
        influence=D-G@v-(B-A@v)@(P@G.mean(0))
        row=dict(i=i,m=m,K=K,la=la,n_pairs=n,p=p,seed=key,
                 nominal=nominal,limit=limit,mineig=emin,hit=hit,cross=cross)
        targets=dict(witness=influence,left=D,right=G@v,proxy=D-G@v0,
            uncontrolled=D-d['rawG'][:,:p]@v0,check=(d['rawG'][:,:p]-G)@v0)
        for name,x in targets.items():
            row[name]=x.mean()
            row[name+'_se']=x.std(ddof=1)/np.sqrt(n)
            row[name+'_ratio']=x.mean()/nominal
        assert abs(row['witness']-(D-G@v).mean())<1.e-9*(1.+abs(row['witness'])) or hit
        out.append(row)
    return out


def check():
    # Check the signed Gram column both by finite differences and a direct
    # covariance assembled from the discrete kernel; no simulator tangent.
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,8.64),(48,.1),(192,1.)):
            key=3188510000+1000*m+K
            d=draws(16,K,m,key)
            z=np.random.default_rng(key+1)
            y=z.normal(size=(16,K,2))+1j*z.normal(size=(16,K,2))
            y=.05*y+(d[0]-1j*d[1])[:,None,:]/np.sqrt(2.)
            dy=.1*(z.normal(size=y.shape)+1j*z.normal(size=y.shape))
            a,g,b,h=contrasts(K)
            v,dv=cubic(y,m,dy,g)
            u,du=cubic(y,m,dy,a)
            Z,R=feature(y,m,dy)
            f=2.e-5
            df=(cubic(y+f*dy,m,dy,g)[0]-cubic(y-f*dy,m,dy,g)[0])/(2.*f)
            model=Static(d,m,la)
            J=exact_contrasts(K)[3]
            model.C=0.
            model.H=la*J
            s=d[6]**2
            den=clipped(s*pooled_scale(d))
            A=model.H0(s,den)[0][:,:,0]
            k=response(model.x,m)/den
            w=(1j*model.x*d[5]*k.conj()).real
            process=(model.D*abs(k)**2+w*w).sum(1)+2.*model.shared*w.prod(1)
            Vg=la*(a@np.minimum.outer(np.arange(K),np.arange(K))@g)/K**2
            E=context(model.x,den)*(Vg*process)[:,None]
            row=dict(m=m,K=K,la=la,seed=key,feature=abs(Z[:,0]-u).max(),
                     tangent=abs(R[:,0]-du).max(),cubic=abs(dv-df).max(),
                     covariance=np.linalg.norm(A-E)/(1.+np.linalg.norm(E)))
            assert max(row[k]for k in ('feature','tangent','cubic','covariance'))<1.e-6,row
            rows.append(row)
    save('gramaudit_cubic_local',rows)
    print('cubic',max(row['cubic']for row in rows),'cov',max(row['covariance']for row in rows),flush=True)


def main():
    check()
    rows=[]
    t=time.perf_counter()
    for i,(m,K,la)in enumerate(DESIGN):
        group=one(i,m,K,la,2048 if K<3072 else 512)
        print(i,m,K,la,'ratios',*[round(g['witness_ratio'],4) for g in group],
              'se',round(group[-1]['witness_se']/group[-1]['nominal'],4),
              round(time.perf_counter()-t,1),flush=True)
        rows+=group
        save('gramaudit_cubic',rows)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='check':check()
    else:main()
