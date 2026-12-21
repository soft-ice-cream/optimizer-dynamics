"""Independent rank-one correction and local Hessian checks."""
from common import np,save
from scipy.special import logsumexp
from gramaudit_phase_erm import (setup,mesh,pack,features,encode,decode,
    physical_data,targets,compress,objective,centered,control_per_point,
    evaluate,normalization,RADIUS,curvature_certificate,lower_control)
from coframe_system import stack
from quotient_finite import speed

SEED=3187891600


def direct_control(theta,M):
    x,E,b,c=M
    v,A=decode(theta,len(b))
    I=np.eye(len(b))
    P=I+A
    C=np.linalg.inv(P)
    mu=C@v
    if c>0:
        Q=np.linalg.inv(C+np.outer(b,b))
        Q0=np.linalg.inv(I+np.outer(b,b))
    else:
        P0=np.linalg.svd(b[None,:])[2][1:].T
        Q=P0@np.linalg.inv(P0.T@C@P0)@P0.T
        Q0=P0@P0.T
    return x@(Q@mu)-.5*np.einsum('ij,nij->n',Q-Q0,E)


def direct_ratio(meta,angular,y,theta):
    v,A=decode(theta,meta['p'])
    P=np.eye(4)+meta['U']@A@meta['U'].T
    mean=np.linalg.solve(P,meta['U']@v)
    C=meta['L']@np.linalg.inv(P)@meta['L'].T
    B=meta['L']@meta['L'].T
    rot,center,prior=angular
    u=stack(y[:,None,:]*rot)-center
    def lp(x,C):
        q=np.einsum('nmi,ij,nmj->nm',x,np.linalg.inv(C),x)
        return logsumexp(prior-.5*q,1)-.5*np.linalg.slogdet(C)[1]
    return lp(u,B)-lp(u-mean@meta['L'].T,C)


def checks():
    rows=[]
    for K in (8,32,128):
        for i,scenario in enumerate(('normal','none','finite','strong')):
            seed=SEED+5*K+i
            rng=np.random.default_rng(seed+1000)
            a=setup(K,scenario)
            d=a['d']
            angular=mesh(a)
            fine=mesh(a,11.5,136.)
            z=physical_data(a,15,seed,verify=True)
            records=pack(a,z['y'],angular)
            full=pack(a,z['y'],angular,prune=False)
            dense=pack(a,z['y'],fine)
            δ=lambda x,y:np.max(abs(x-y))
            velocity=δ(a['b'],speed(a['a'],d,True)[0])
            shape=np.linalg.eigvalsh(a['W']@(a['a']['heatcov']+a['a']['phasecov'])@a['W'].T)
            white=δ(shape,1.)
            assert max(velocity,white)<1.e-10
            for method in ('raw','all','hard','finite','micro','microphase'):
                M=targets(a,z,method)
                tune=compress(M)
                h=2.e-5
                step=rng.normal(size=a['dim'])
                step/=np.linalg.norm(step)
                theta=rng.normal(size=a['dim'])
                theta*=RADIUS/np.linalg.norm(theta)
                f=lambda t:objective(t,a['p'],records,tune)
                value,g,H=f(theta)
                p=f(theta+h*step)
                q=f(theta-h*step)
                grad=abs(g@step-(p[0]-q[0])/(2.*h))
                hess=δ(H@step,(p[1]-q[1])/(2.*h))
                direct=direct_control(theta,M)
                dense_ratio=direct_ratio(a,angular,z['y'],theta)
                given=evaluate(theta,a['p'],records,M)
                dot=δ(given,dense_ratio+direct)
                coeff=δ(control_per_point(theta,M),direct)
                center=abs(centered(theta,tune)[0]-direct.mean())
                val=abs(value-given.mean())
                ref=objective(theta,a['p'],full,tune)
                prune=max(δ(t,r)for t,r in zip((value,g,H),ref))
                test=objective(theta,a['p'],dense,tune)
                grid=max(δ(t,r)for t,r in zip((value,g,H),test))
                lower=curvature_certificate(a,records)-lower_control(M)
                assert max(grad,hess)<5.e-7,(K,scenario,method,grad,hess)
                assert max(dot,coeff,center,val,prune)<1.e-8,(K,scenario,method,dot,coeff,center,val,prune)
                assert np.linalg.eigvalsh(H)[0]>=lower-1.e-9
                rows.append(dict(K=K,scenario=scenario,seed=seed,n=len(z['y']),method=method,
                                 rho=a['rho'],width=len(angular[2]),velocity=velocity,white=white,
                                 angular=grid,gradient=grad,hessian=hess,control=coeff,
                                 centered=center,ratio=dot,objective=val,prune=prune,
                                 lower=lower,mineig=np.linalg.eigvalsh(H)[0]))
            print(K,scenario,max(r['angular']for r in rows[-6:]),flush=True)
    save('gramaudit_phase_erm_check',rows)
    print({k:max(r[k]for r in rows)for k in list(rows[0])[7:-2]},flush=True)


if __name__=='__main__':checks()
