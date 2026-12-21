"""Independent microstep, finite-difference, and conditional-centering tests."""
from common import np, save, time
from period_core import draws
from period_bounded import simulate
from readrisk_core import feature, actual, response
from gram_control import matched, coefs
from gramaudit_moments import contrasts, exact_contrasts, SEED, SIG_LO, SIG_HI, AMP
from gramaudit_anti import Static, controls, projected, sensor_corrections, truncated_rank
from etaudit_affine import native, real
from scipy.special import roots_legendre


def check_local():
    rows=[]
    for m in (1,2,3):
        for j,(K,la) in enumerate(((4,.1),(12,1.),(48,.1),(192,1.),(512,.0003))):
            seed=SEED+1000*m+10*j
            d=draws(32,K,m,seed)
            t=np.random.default_rng(seed+1).uniform(-1.,1.,len(d[0]))
            theta=AMP*t
            y,dy=actual(d,m,theta,la/K)[:2]
            z,dz=feature(y,m,dy)
            eps=1.e-4
            f=lambda p:simulate(d,m,theta+p*eps,la/K)[0]
            yp,yn,yq,yr=(f(i) for i in (1.,-1.,2.,-2.))
            yd=(8.*(yp-yn)-(yq-yr))/(12.*eps)
            fd=(8.*(feature(yp,m)-feature(yn,m))-(feature(yq,m)-feature(yr,m)))/(12.*eps)
            # Test the feature Jacobian separately under arbitrary perturbations.
            q=np.random.default_rng(seed+2)
            delta=q.normal(size=y.shape)+1j*q.normal(size=y.shape)
            v=feature(y,m,delta)[1]
            h=1.e-7
            vref=(feature(y+h*delta,m)-feature(y-h*delta,m))/(2.*h)
            s=d[6]**2
            model=Static(d,m,la)
            F,I,V=model.law(s,s)
            a,b=matched(d,m,la)
            scale,trend=projected(d,m,la)
            _,_,N,M=coefs(d,m,la,t,z,dz)
            est=controls(d,m,la,t)
            g=((model.R/s).conj()*trend).real.sum(1)
            deriv=0.
            for l in range(2):
                H=np.zeros_like(s)
                H[:,l]=s[:,l]*1.e-5
                low=model.H0(s,s-H)
                high=model.H0(s,s+H)
                ex=model.deriv(s,l)
                for u,w,v0 in zip(low,high,ex):
                    coeff=(2.*H[:,l]).reshape((-1,)+(1,)*(v0.ndim-1))
                    r=(w-u)/coeff
                    deriv=max(deriv,np.linalg.norm((r-v0).ravel())/(1.+np.linalg.norm(v0.ravel())))
            alpha=contrasts(K)[0]
            P=np.eye(K)-np.outer(alpha,alpha)/(alpha@alpha)
            L=np.diff(P,axis=0)
            denominator=4.*(K-1)*(1.-1./(2.*K**3*(alpha@alpha)))
            row=dict(seed=seed,m=m,K=K,la=la,nominal=abs(y-f(0.)).max(),dy=abs(dy-yd).max(),
                   dz=abs(dz-fd).max(),feature=np.linalg.norm(v-vref)/(1.+np.linalg.norm(vref)),
                   deriv=deriv,projection=abs(L@alpha).max(),
                   normalization=abs(2.*np.sum(L*L)/denominator-1.),
                   slope=np.max(abs(g-a['g'])),static=max(abs(V.sum(1)-a['V']).max(),
                         abs(I.sum(1)-a['I']).max(),abs(F-a['F']).max()),
                   gram=np.linalg.norm(est['static'][0]-N['static'])/(1+np.linalg.norm(N['static'])),
                   rhs=np.linalg.norm(est['static'][1]-M['static'])/(1+np.linalg.norm(M['static'])))
            assert max(row[k] for k in ('nominal','dy','dz','feature','deriv','projection',
                'normalization','slope','static','gram','rhs'))<1.e-5, row
            rows.append(row)
    save('gramaudit_local',rows)
    print('local', {k:max(r[k] for r in rows) for k in tuple(rows[0])[4:]},flush=True)


def check_clipping():
    rows=[]
    x,w=roots_legendre(64)
    for m in (1,2,3):
        seed=SEED+10000+m
        d0=draws(1,12,m,seed)
        for v in (1.e-3,.2,.83,.997,1.,1.002,1.25,3.,100.):
            for l in (0,1):
                # Split the integral at the clipping threshold. For the second
                # coordinate keep all other variables at a fixed realized value.
                z=(SIG_LO if v<1. else SIG_HI)/np.sqrt(v)
                z=np.clip(z,SIG_LO,SIG_HI)
                nodes=np.r_[SIG_LO,z,SIG_HI]
                u=np.concatenate([.5*(left+right)+.5*(right-left)*x for left,right in zip(nodes,nodes[1:])])
                wt=np.concatenate([.5*(right-left)*w for left,right in zip(nodes,nodes[1:])])/(SIG_HI-SIG_LO)
                d=tuple(np.repeat(a,len(u),axis=0) for a in d0)
                d[6][:,l]=u
                model=Static(d,m,1.)
                V=np.ones_like(d[6]);V[:,l]=v
                _,edge=sensor_corrections(model,d[6],V)
                vals=[]
                for arr in edge:
                    a=arr.reshape(len(u),-1)
                    vals.append(np.linalg.norm(wt@a)/(1.+np.linalg.norm(wt@abs(a))))
                row=dict(seed=seed,m=m,l=l,V=v,gram=vals[0],rhs=vals[1])
                rows.append(row)
                assert max(vals)<1.e-9,row
    save('gramaudit_clipping',rows)
    print('edge',max(max(a['gram'],a['rhs']) for a in rows),flush=True)


def check_micro():
    # Use a separate real tangent of every raw kick. The backwards sweep
    # returns derivatives in all independent Gaussian coordinates at once.
    rows=[]
    for m in (1,2,3):
        for shared in (False,True):
            seed=SEED+20000+100*m+int(shared)
            for K in (4,12,24,48,96,192,384,768):
                la=1.
                eps=la/K**2
                b=la/np.sqrt(K)
                d=draws(1,K,m,seed,clock='shared' if shared else 'independent')
                x=(d[0][0]-1j*d[1][0])/np.sqrt(2.)
                R=response(x[None],m)[0]
                weight=real(R/d[6][0])
                a,c,g,h=contrasts(K)
                C,H,L,J,W=exact_contrasts(K)
                model=Static(d,m,la)
                s=d[6]**2
                F,I,V=model.law(s,s)
                rho=I.sum()
                sensor=weight@weight
                process=(V.sum()-C*sensor)/H
                blocks=[]
                for j in range(K):
                    t,x,_=native(m,x,*(v[0] for v in d[2:7]),eps,shared,j==0)
                    blocks.append(t)
                q=np.zeros((4,2))
                r=np.zeros(2)
                cov=np.zeros((2,2))
                for k in range(K-1,-1,-1):
                    t=blocks[k]
                    w=weight[:,None]*np.array([[a[k],c[k]]])
                    u=t.B.T@q+t.C.T@w
                    r+=t.r@q+t.q@w
                    cov+=u.T@u
                    q=t.A.T@q+t.H.T@w
                target=process*np.array([[H,J],[J,W]])
                rel=(cov-target)/abs(target)
                dres=(r/b-np.array([rho,0.]))/rho
                row=dict(seed=seed,m=m,shared=int(shared),K=K,la=la,
                         slope=dres[0],cubic=dres[1],cov_slope=rel[0,0],
                         cov_cross=rel[0,1],cov_cubic=rel[1,1],
                         cross=cov[0,1],cross_proxy=target[0,1],rho=rho)
                if K==768:
                    assert max(abs(dres))<.01 and abs(rel).max()<.02, row
                rows.append(row)
    save('gramaudit_micro',rows)
    print('micro', {k:max(abs(r[k]) for r in rows if r['K']==768) for k in
                               ('slope','cubic','cov_slope','cov_cross','cov_cubic')},flush=True)


if __name__=='__main__':
    check_local()
    check_clipping()
    check_micro()
