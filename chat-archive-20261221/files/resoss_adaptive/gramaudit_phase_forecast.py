"""Deterministic leading gradient covariance and local ERM risk prediction.

For an affine endpoint G and quadratic thermal response Q, this computes
E[Q|G] and Cov(Q|G) in O(K) fixed-dimensional operations. The latter uses
Hessian-vector products along four endpoint directions, never a dense
4K by 4K Hessian except in the independent small-K validation.
"""
from common import np,save,table
from gramaudit_phase_erm import setup,encode
from gramaudit_phase_slow import plan,endpoint_features
from gramaudit_phase_interpret import fisher
from gramaudit_phase_angle import geometric
from gramaudit_phase_order_check import exact_angular_score
from numpy.polynomial.hermite_e import hermegauss
from itertools import product

def contraction(meta,p,verify=False):
    A,H=p['A'],p['H']
    K=len(A)
    J=.5*(A+np.eye(4))
    R=np.linalg.cholesky(p['R'])
    U=p['L'].copy()
    T=meta['W'].copy()
    endpoint=np.zeros((K,4,4))
    propagated=np.zeros_like(H)
    for j in range(K-1,-1,-1):
        endpoint[j]=U@J[j]@R
        propagated[j]=np.einsum('ij,jab->iab',T,H[j])
        U=U@A[j]
        T=T@A[j]
    # qmid[j] is the first state just before the nonlinear Hessian acts,
    # differentiated along the four orthonormal endpoint directions.
    qmid=np.zeros((K,4,4))
    L=np.zeros((4,4))
    for j in range(K):
        inc=R@endpoint[j].T
        qmid[j]=L+.5*inc
        L=A[j]@qmid[j]+.5*inc
    X=np.zeros((4,4,4))
    col=np.zeros((K,4,4,4))
    for j in range(K-1,-1,-1):
        B=propagated[j]@qmid[j]
        col[j]=R.T@(.5*B+J[j].T@X)
        X=B+A[j].T@X
    E=endpoint.transpose(1,0,2).reshape(4,-1)
    D=col.transpose(1,0,2,3).reshape(4,4*K,4)
    M=.5*p['mixed']
    eps=max(abs(E@E.T-np.eye(4)).max(),abs(E@D-M).max())
    unused=D-E.T@M
    tensor=4.*np.einsum('ila,jlb->ijab',unused,unused)
    constant=p['residual']-np.trace(tensor,axis1=2,axis2=3)
    if verify:
        n=4*K
        L=np.zeros((4,n))
        Q=np.zeros((4,n,n))
        for j in range(K):
            inc=np.zeros_like(L)
            inc[:,4*j:4*j+4]=R
            Mid=L+.5*inc
            Q=np.einsum('ij,jab->iab',A[j],Q)+Mid.T@H[j]@Mid
            L=A[j]@Mid+.5*inc
        Q=np.einsum('ij,jab->iab',meta['W'],Q)
        E0=p['L']@L
        P=np.eye(n)-E0.T@E0
        F=(P@Q@P).reshape(4,n*n)
        eps=max(eps,abs(E0-E).max(),abs(Q@E0.T-D).max(),abs(2.*F@F.T-constant).max())
    if eps>=1.e-10:raise ArithmeticError(('Endpoint contraction mismatch',eps))
    if np.linalg.eigvalsh(constant).min()<-1.e-10:raise ArithmeticError('Invalid orthogonal residual')
    return constant,tensor,eps

def conditional(constant,tensor,G):
    return constant+np.einsum('ijab,na,nb->nij',tensor,G,G)

def cubature(order):
    a,w=hermegauss(order)
    i=np.array(list(product(range(order),repeat=5)))
    return a[i[:,:4]],a[i[:,4]],np.prod(w[i]/np.sqrt(2.*np.pi),axis=1)

def integration(meta,p,c,t,order):
    G,W,weight=cubature(order)
    b=meta['b']
    B=np.linalg.inv(np.eye(4)+np.outer(b,b))
    z=G+W[:,None]*b
    T=np.broadcast_to(np.eye(4),(len(G),4,4))
    prod=z[:,None,:,None]*T[:,:,None,:]
    L=encode(T@B,B@(prod+prod.swapaxes(2,3))@B).swapaxes(1,2)
    V=conditional(c,t,G)
    avg=endpoint_features(G,p)
    inner=np.einsum('nij,nj->ni',L,avg)
    angular=exact_angular_score(meta,G,W)
    f=lambda a:(a.T*weight)@a
    E=lambda a:weight@a
    cov=lambda a:f(a-E(a))
    source=np.einsum('n,nij->ij',weight,L@V@L.swapaxes(1,2))
    assert np.max(abs(E(angular)))<1.e-12
    assert np.max(abs(E(inner)-np.r_[B@p['average'],np.zeros(10)]))<1.e-12
    assert abs(np.trace(source[:4,:4])-p['lower'])<1.e-12
    return dict(endpoint=source,first=source+cov(angular-inner),thermal=cov(angular))

def forecast(meta,verify=False):
    p=plan(meta)
    c,t,err=contraction(meta,p,verify)
    Y=integration(meta,p,c,t,4)
    delta=0.
    if verify:
        extra=integration(meta,p,c,t,5)
        delta=max(abs(Y[k]-extra[k]).max()for k in Y)
        assert delta<1.e-11
    F=fisher(meta)
    I=np.linalg.inv(F)
    b,A,a=geometric(meta)
    h=1./(1.+b@b)
    w=h*h*(-a+3.*h*(b@a)*b)
    L=2.*w@w
    assert np.trace(Y['thermal'][:4,:4])>=L-1.e-12
    B=F[:4,:4]
    signal=.5*p['average']@B@p['average']
    out=[]
    for method,V in Y.items():
        record=dict(method=method,grad=np.trace(V),mean_grad=np.trace(V[:4,:4]),
                    risk=.5*np.trace(I@V),signal=signal,bridge=p['lower'],clock=L,
                    thermal_beta=np.linalg.norm(p['average']),eps=err,grid=delta,
                    min_cov=np.linalg.eigvalsh(V)[0],min_const=np.linalg.eigvalsh(c)[0])
        out.append(record)
    return out

def run():
    rows=[]
    tests=table('gramaudit_phase_order_tests')
    means=table('gramaudit_phase_order_means')
    for K in (8,16,32,64,128,256,512,1024):
        for case in ('none','finite'):
            m=setup(K,case)
            pred=forecast(m,K<=32)
            for d in pred:
                name=d['method']
                sigma=m['d'].heat
                base=dict(K=K,scenario=case,heat=sigma,**d,
                          scaled_grad=d['grad']/sigma**2,scaled_nrisk=d['risk']/sigma**2,
                          scaled_signal=d['signal']/sigma**2)
                for n in (128,512):
                    out=dict(**base,n=n,empirical_grad='',empirical_mean='',empirical_risk='',
                             empirical_se='',empirical_bias='',ratio_grad='',ratio_risk='',
                             ratio_signal='',ratio_mean='')
                    if K<=128:
                        same=lambda z:int(z['K'])==K and z['scenario']==case and int(z['n'])==n
                        y=next(z for z in means if same(z)and z['method']==name)
                        V=float(y['v'])
                        U=float(y['v_mean'])
                        out.update(empirical_grad=V,empirical_mean=U,
                                   ratio_grad=V/d['grad']if d['grad']>0. else '',
                                   ratio_mean=U/d['mean_grad']if d['mean_grad']>0. else '')
                        a0=next(z for z in tests if same(z)and z['method']=='second'and z['baseline']=='zero')
                        out.update(empirical_bias=float(a0['gain']),ratio_signal=float(a0['gain'])/d['signal'])
                        if name!='thermal'or case!='none':
                            row=next(z for z in tests if same(z)and z['method']=='second'and z['baseline']==name)
                            v=float(row['gain'])*n
                            out.update(empirical_risk=v,empirical_se=float(row['se'])*n,
                                       ratio_risk=v/d['risk'])
                    rows.append(out)
            print(K,case,*[format(q['grad']/sigma**2,'.5g')for q in pred],flush=True)
    save('gramaudit_phase_forecast',rows)

if __name__=='__main__':run()
