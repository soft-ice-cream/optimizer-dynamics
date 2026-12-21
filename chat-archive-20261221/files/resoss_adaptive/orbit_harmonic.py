"""Angular variation of the residual to the resonant phase curve.

The real basis is (1,cos(2l),sin(2l),...,cos(2Dl),sin(2Dl)). The weighted
clock second moments, including the bridge subtraction, are known before
seeing a simulator draw. All score controls are centered at fixed inputs.
"""
from phaseform import *
from quotient_finite import finite
def basis(x,order):
    x=np.asarray(x)
    h=2.*x[...,None]*np.arange(1,order+1)
    return np.concatenate((np.ones(x.shape+(1,)),np.stack([np.cos(h),np.sin(h)],axis=-1).reshape(x.shape+(order*2,))),axis=-1)
def fejer(J,offset=0.):
    # Periodic nonnegative PoU on period pi. Column j is a translated kernel.
    t=np.pi*(np.arange(J)+offset)/J
    H=basis(t,J-1)
    A=np.arange(1,J)/J
    w=np.r_[1.,np.repeat(2.*(1.-A),2)]/J
    return (H*w[None]).T
def standard_moments(d,order):
    t=clock_std(d)*2.*np.arange(1,order+1)
    p=np.exp(-.5*t*t)
    x=np.zeros((1+2*order,3))
    x[0,0]=1.
    x[1::2,0]=p
    x[2::2,1]=t*p
    x[1::2,2]=-t*t*p
    return x
def real_harmonics(d,alpha):
    """E{e^{i alpha lambda} [Cov(H,H|lambda)]}, complex H vs H*/H."""
    r,f,u=initial(d);s=clock_std(d)
    K,m=d.K,d.m
    C=np.minimum(r[:,None],r[None])-r[:,None]*r[None]
    H=np.zeros((K,m,K,m),complex);J=np.zeros_like(H)
    for i,n in enumerate(f):
        for j,h in enumerate(f):
            for w,v in ((-h,H),(h,J)):
                # q = conditional variance, plus the variance of conditional means.
                q=n**2*(r*(1.-r))[:,None]+w**2*(r*(1.-r))[None]+(alpha+n*r[:,None]+w*r[None])**2
                lead=-.5*s*s*q
                inc=-s*s*n*w*C
                p=np.sign(inc)*np.exp(lead+np.maximum(inc,0.))*(-np.expm1(-abs(inc)))
                z=p*phasor(u*n)[:,None]*phasor(u*w)[None]
                v[:,i,:,j]=z.reshape(K,S,K,S).sum((1,3))
    return H,J
@lru_cache(24)
def weighted_cov(d,order):
    out=[phase_cov(d)]
    for a in range(1,1+order):
        u=real_harmonics(d,2*a);v=real_harmonics(d,-2*a)
        for c1,c2 in ((.5,.5),(-.5j,.5j)):
            out.append(flatten_moments(*[c1*x+c2*y for x,y in zip(u,v)]))
    return np.stack(out)
def center(a,d,order,mode='clock_microphase'):
    """Analytic expectation E phi(lambda) * unweighted score control."""
    h=speed(a,d,True)
    n=len(h)
    I=np.broadcast_to(np.eye(4),(n,4,4))
    p=standard_moments(d,order)
    clock=mode.startswith('clock_')
    phase=mode.endswith('microphase')
    U=h/(1.+inner(h,h))[:,None]if clock else 0.*h
    B=I-outer(U,h)
    T=B@a['W']@a['D']
    q=weighted_cov(d,order)if phase else None
    out=[]
    for j,(c0,c1,c2)in enumerate(p):
        V=outer(U,U)*c2
        if phase and j>0:
            V=V+T@(q[j]-c0*q[0])@T.transpose(0,2,1)
        out.append(vector(U*c1,V))
    return np.stack(out,axis=1)
def ctrl(a,d,k,order,mode):
    w=endpoint(k['angle'],d)
    v=k['raw']-k[mode.split('_',1)[1]]
    if mode.startswith('clock_'):v=finite(v,speed(a,d,True),w)
    turns=basis(k['angle'],order)
    return turns[:,:,None]*v[:,None]-center(a,d,order,mode)
@njit
def _harmonic_score(y,ang,shift,prior,W,E,keep):
    """Fourier-resolved posterior mass and standardized first + second score."""
    n=len(y);L=len(ang);M=E.shape[1]
    Q=np.zeros((n,M,15))
    z=np.empty(L)
    X=np.empty((L,4))
    U=np.empty(15)
    top=np.empty(n)
    for a in range(n):
        mx=-np.inf
        u,v,p,q=y[a]
        for j in range(L):
            t=ang[j,0]*u-ang[j,1]*v-shift[a,0,j]
            h=ang[j,1]*u+ang[j,0]*v-shift[a,1,j]
            r=ang[j,2]*p-ang[j,3]*q-shift[a,2,j]
            s=ang[j,3]*p+ang[j,2]*q-shift[a,3,j]
            w=prior[j]
            for i in range(4):
                x=W[a,i,0]*t+W[a,i,1]*h+W[a,i,2]*r+W[a,i,3]*s
                X[j,i]=x
                w-=.5*x*x
            z[j]=w;mx=max(mx,w)
        tot=0.
        for j in range(L):
            if z[j]<mx-keep:continue
            weight=exp(z[j]-mx);tot+=weight
            U[0]=1.
            m=9
            for i in range(4):
                x=X[j,i]
                U[1+i]=x
                U[5+i]=(x*x-1.)/sqrt(2.)
                for b in range(i+1,4):
                    U[m]=x*X[j,b];m+=1
            for l in range(M):
                p0=weight*E[j,l]
                for i in range(15):Q[a,l,i]+=p0*U[i]
        Q[a]/=tot
        top[a]=mx+log(tot)
    return Q,top
def mark_grid(d,order,size=None,radius=7.5):
    if size is None:size=95 if 0.<d.nu<.05 else max(640,128*int(np.ceil(d.m*d.nu/d.heat)))
    ang,H,prior=grid(d,size,radius)
    phi=clock_std(d)*np.linspace(-radius,radius,size+1)if d.nu else np.zeros(1)
    E=basis(phi,order)
    return ang,H,prior,E
def labelled(a,Y,d,order,size=None,radius=7.5,cut=55.):
    ang,H,prior,E=mark_grid(d,order,size,radius)
    C=stack(a['last'])+a['bias']
    v=C[:,:,None]+(a['D'].reshape(4*len(Y),-1)@H.T).reshape(len(Y),4,-1)
    q,ll=_harmonic_score(Y,ang,v,prior,a['W'],E,cut)
    ll-=np.linalg.slogdet(a['L'])[1]+2.*np.log(2.*np.pi)
    return q[:,:,0],q[:,:,1:],ll
def sample_h(g,a,z,t,s,d,order,modes):
    from quotient_variance import reduced
    y=reduced(a,g,z,t,d,s)
    W,S,L=labelled(a,y['end'],d,order)
    out=dict(feature=a['feature'],occ=W,plain=S,angle=y['angle'],ll=L)
    for mode in modes:
        if mode=='plain':continue
        out[mode]=S-ctrl(a,d,y,order,mode)
    return out
def check():
    from quotient_variance import reduced
    from numpy.polynomial.hermite_e import hermegauss
    tests=[]
    for k in ('A','B','D','E','G','H'):
        d=DESIGNS[k];order=3
        seed0=3930000000+1000*'ABCDEFGH'.index(k)
        z,t=conditions(24,seed0)
        g,a=input_data(z,t,d)
        y=reduced(a,g,z,t,d,seed0+2)
        Q=weighted_cov(d,order)
        e=abs(Q[0]-flatten_moments(*real_harmonics(d,0))).max()
        # Independent full terminal quadrature using randomly chosen microstep pairs.
        # Integrate conditional bridge covariance, not the unconditional fast energy.
        r,f,u=initial(d);sd=clock_std(d)
        b,w=hermegauss(180);w/=np.sqrt(2.*np.pi)
        E=basis(b*sd,order)
        ftest=np.array([w@(E*(q[:,None]))for q in (np.ones_like(b),b,b*b-1.)]).T
        me=abs(ftest-standard_moments(d,order)).max()
        rng=np.random.default_rng(seed0+3)
        hh=clock_std(d)
        for a1,a2 in rng.integers(0,2*d.m*d.K,size=(10,2)):
            i=(a1//(2*d.m))*S+np.arange(S)
            j=(a2//(2*d.m))*S+np.arange(S)
            n=f[a1%d.m];l=f[a2%d.m]
            o=r[i,None];p=r[j][None]
            def mat(sign):
                h=l*sign
                # Compare integrals of random phase products and of two means.
                t0=n*n*o*(1.-o)+h*h*p*(1.-p)
                T=t0+2.*n*h*(np.minimum(o,p)-o*p)
                off=phasor(u[i,None]*n+u[j][None]*h)
                W=off*(np.exp(-.5*hh*hh*T)-np.exp(-.5*hh*hh*t0))
                return np.einsum('ij,bij->b',W,phasor(hh*b[:,None,None]*(n*o+h*p)))
            H,J=mat(-1),mat(1)
            x1=(a1//d.m)%2;x2=(a2//d.m)%2
            q0=[[H.real+J.real,J.imag-H.imag],[J.imag+H.imag,H.real-J.real]][x1][x2]*.5
            e=max(e,abs(Q[:,a1,a2]-(w*q0)@E).max())
        W,V,ll=labelled(a,y['end'],d,order)
        size=95 if 0.<d.nu<.05 else max(640,128*int(np.ceil(d.m*d.nu/d.heat)))
        q=points(a,y['end'],d,size,7.5,96)
        mass=abs(W[:,0]-1.).max()
        err=max(abs(q['score']-V[:,0]).max(),abs(ll-q['logref']).max())
        F=fejer(order+1)
        B=basis(np.linspace(-10.,10.,2000),order)@F
        part=max(-B.min(),abs(B.sum(1)-1.).max())
        C=ctrl(a,d,y,order,'clock_microphase')
        vv=finite(y['raw']-y['microphase'],speed(a,d,True),endpoint(y['angle'],d))
        control=max(abs(C[:,0]-vv).max(),abs((F.T@C).sum(1)-vv).max())
        assert max(e,me,mass,err,part,control)<1.e-8
        row=dict(group=k,phase=e,moment=me,mass=mass,score=err,partition=part,control=control)
        print(row,flush=True);tests.append(row)
    save('orbit_harmonic_check',tests)
if __name__=='__main__':check()
