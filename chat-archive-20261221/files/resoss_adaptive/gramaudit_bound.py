"""Asymptotic random-design lower bounds against exact-posterior OLS.

The optimized bound ranges over context functions multiplying the cubic
observable gg3-2*cbar. This is a restricted Hilbert-space optimization, not a
claim about all estimators or a minimax lower bound. No physical draws or
true-posterior evaluations are needed in the deterministic integration.
"""
from common import np, save, time
from gramaudit_moments import AMP, terms, SIG_LO, SIG_HI
from scipy.special import roots_legendre

C,H,L,J,W=1./12.,1./120.,1./2800.,-1./16800.,1./252000.
VALUES=(.0003,.1,1.,8.64)


def moment(a,b,k):
    return (b**(k+1)-a**(k+1))/((k+1)*(b-a))


D1=moment(.055,.22,1)*moment(.18,.75,1)
D2=moment(.055,.22,2)*moment(.18,.75,2)
V1=moment(.5,1.75,2)
V2=moment(.5,1.75,4)


def conditional(m,p,u,s,t):
    # Given the two actions and the two sensor variances. The phase remains
    # uniform, the clock speed remains hidden, and the common clock coin is fair.
    c=2.**(-m-1)
    r1=c*m*m*p**(m-1)*u
    r2=c*p**m
    h=r1/s+r2/t
    a,b=r1/s**2,r2/t**2
    y=c*m*m*p**m*u
    k=1./s**2+1./t**2+1./(s*t)
    z=1./(s*t)
    clock=.5*y*V1*k
    clock2=.375*y*y*V2*(k*k+z*z)
    mean=D1*(a+b)+clock
    var=(D2-D1*D1)*(a*a+b*b)+clock2-clock*clock
    return h,mean,var


def local():
    # Independent product rule of degree sufficient for each latent moment.
    x,w=roots_legendre(4)
    q=.1375+.0825*x
    t=.465+.285*x
    speed=1.125+.625*x
    angles=2.*np.pi*np.arange(8)/8.
    i1,i2,i3,i4,j,a,o=np.meshgrid(*([np.arange(4)]*5+[np.arange(8),np.arange(2)]),
                                    indexing='ij')
    mass=(w[i1]*w[i2]*w[i3]*w[i4]*w[j])/(2.**5*8.*2.)
    D=q[i1]*t[i2]
    E=q[i3]*t[i4]
    wave=speed[j]**2*np.cos(angles[a])**2
    rows=[]
    for m in (1,2,3):
        for p,u,s,t in ((.45,1.85,.018**2,.16**2),(1.15,1.15,.07**2,.07**2),
                        (1.85,.45,.16**2,.018**2),(1.4,1.25,.021**2,.037**2)):
            h,y,v=conditional(m,p,u,s,t)
            c=2.**(-m-1)
            j0=c*(m*m*p**(m-1)*u*D/s**2+p**m*E/t**2)
            j1=c*m*m*p**m*u*wave*(1./s**2+1./t**2+2.*o/(s*t))
            yy=np.sum(mass*(j0+j1))
            vv=np.sum(mass*(j0+j1-yy)**2)
            assert abs(yy/y-1.)<1.e-12 and abs(vv/v-1.)<1.e-12
            rows.append(dict(m=m,p=p,u=u,s=s,t=t,mean=y,var=v,meanerr=abs(yy/y-1.),varerr=abs(vv/v-1.)))
    save('gramaudit_bound_local',rows)
    print('moments',max(q['meanerr']for q in rows),max(q['varerr']for q in rows),flush=True)


def blocks(m,order,max_rows=160000):
    x,w=roots_legendre(order)
    a=1.15+.7*x
    r=(.089+.071*x)**2
    index=np.arange(order**2)
    b=index//order
    c=index%order
    wt=w[b]*w[c]*.25
    p=a[b]
    s=r[c]
    width=max(1,max_rows//len(index))
    for low in range(0,len(index),width):
        n=index[low:low+width]
        weight=np.outer(wt[n],wt).ravel()
        p1,u,s1,t=map(np.ravel,np.broadcast_arrays(p[n,None],p[None,:],s[n,None],s[None,:]))
        h,j,v=conditional(m,p1,u,s1,t)
        F=np.column_stack([np.ones(len(p1)),np.tanh((p1-1.15)/.4),np.tanh((u-1.15)/.4),
                           np.tanh(.8*np.log(s1/.07**2)),np.tanh(.8*np.log(t/.07**2))])
        yield weight,F,h,j,v


def constants(m,la,p):
    I,U=terms(m)
    M=C*I[:p,:p]+la*H*U[:p,:p]
    B=AMP*C*I[:p,0]/3.
    v=np.linalg.solve(M,B)
    return M,B,v


def integrate(m,order):
    params={(la,p):constants(m,la,p)for la in VALUES for p in (1,5)}
    outputs={q:dict(Q=np.zeros((q[1],q[1])),z=np.zeros(q[1]),w=0.,rho=0.,var=0.,zero=0.)
             for q in params}
    checkI=np.zeros((5,5))
    checkU=np.zeros((5,5))
    for mass,F,h,j,vj in blocks(m,order):
        checkI+=F.T@(F*(mass*h)[:,None])
        checkU+=F.T@(F*(mass*j)[:,None])
        for la in VALUES:
            V=C*h+la*H*j
            V3=L*h+la*W*j
            c=la*J*j
            Q=V*V3+2.*c**2+la**2*(H*W+2.*J**2)*vj
            assert np.all(Q>3.*c*c) and np.all(vj>=0.)
            k=-(c*V+3.*la**2*J*H*vj)
            wt=mass/Q
            for p in (1,5):
                M,B,v=params[la,p]
                X=F[:,:p]
                u=X@v
                # Delta = E[X*r*(g*g3-2*cbar) | Gamma] in the limit.
                d=u*k
                z=outputs[la,p]
                z['Q']+=X.T@(X*(wt*d*d)[:,None])
                z['z']+=X.T@(wt*d*c)
                z['w']+=wt@(c*c)
                z['rho']+=mass@(u*d/(-c))
                z['var']+=mass@(Q/c**2-1.)
                z['zero']+=mass@(u*u*V)
    I,U=terms(m)
    error=max(np.linalg.norm(checkI-I)/np.linalg.norm(I),np.linalg.norm(checkU-U)/np.linalg.norm(U))
    rows=[]
    for (la,p),z in outputs.items():
        M,B,v=params[la,p]
        T=z['Q']+np.outer(z['z'],z['z'])/(1.-z['w'])
        G=np.linalg.solve(M,T)
        R=v@B
        base=R*R/(z['var']*R)
        simple=z['rho']**2/(z['var']*R)
        vector=np.trace(G)
        scalar=v@T@v/R
        assert vector>=scalar*(1.-1.e-9) and scalar>=simple*(1.-1.e-9) and simple>=base
        rows.append(dict(m=m,order=order,la=la,p=p,R=R,normalized_unscaled=base/R,
            normalized_simple=simple/R,normalized_opt_scalar=scalar/R,normalized_opt_vector=vector/R,
            lower=vector,witness_variance=z['var'],witness_rho=z['rho'],w=z['w'],
            mineig=np.linalg.eigvalsh(T)[0],quad=error,Rerror=abs(z['zero']/R-1.)))
    return rows


def main():
    local()
    rows=[]
    start=time.perf_counter()
    for m in (1,2,3):
        old=None
        for order in (20,30,40,48):
            group=integrate(m,order)
            for i,row in enumerate(group):
                row['refine']=''if old is None else abs(row['lower']/old[i]['lower']-1.)
            print('m',m,'order',order,'err',group[0]['quad'],'refine',max(r['refine']for r in group),
                  round(time.perf_counter()-start,2),flush=True)
            rows+=group
            old=group
        save('gramaudit_bound',rows)
    save('gramaudit_bound_summary',[r for r in rows if r['order']==48])


if __name__=='__main__':main()
