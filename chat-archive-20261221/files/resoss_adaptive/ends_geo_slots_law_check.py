"""Independent finite calculations for the normalization and sign-averaging lemmas."""
from common import np,save
from itertools import product
import ends_geo_slots_moment as mat

def sign_check(seed):
    g=np.random.default_rng(seed)
    n=6;d=3;p=9
    e=g.normal(size=(n,d));J=g.normal(size=(n,d,p))
    signs=np.array(list(product((-1.,1.),repeat=n)))
    # L = ||sum_j s_j e_j||^2, e_j are locally affine in a p-vector.
    v=signs@e
    loss=np.sum(v*v,axis=1)
    grad=2.*np.einsum('ni,idp,nd->np',signs,J,v)
    target=np.sum(e*e)
    expectation=2.*np.einsum('id,idp->p',e,J)
    var=gradvar=0.
    for j in range(n):
        for k in range(j):
            var+=4.*(e[j]@e[k])**2
            z=e[j]@J[k]+e[k]@J[j]
            gradvar+=4.*(z@z)
    errors=dict(mean=abs(loss.mean()-target),gradient=np.max(abs(grad.mean(0)-expectation)),
                variance=abs(loss.var()-var),gradient_variance=abs(grad.var(0).sum()-gradvar))
    assert max(errors.values())<1.e-8
    return dict(seed=seed,loss=target,lossvar=var,gradvar=gradvar,**errors)

def weighted_check(seed):
    g=np.random.default_rng(seed)
    n=16
    L=g.normal(size=(n,2,2))
    T=g.normal(size=(n,2,2))
    S=.1*np.eye(2)+L@np.swapaxes(L,1,2)
    D=.2*np.eye(2)+T@np.swapaxes(T,1,2)
    p=g.exponential(size=n);p/=p.sum()
    a=.14;b=.02
    P,Q=mat.raw_moments(S,D,a,b)
    kappa=mat.tanhc(g.normal(size=n)*10.**g.uniform(-4,12))
    z=p@kappa
    A,B=[np.einsum('i,ijk->jk',p*kappa,h)/z for h in (P,Q)]
    x,y=mat.raw_moments(S[0],D[0],a,b)
    s=float(g.random());V=1.+g.random()
    loss=lambda h,u,q:V*np.dot(p,(h-kappa)**2+kappa*np.sum((u-P)**2+(q-Q)**2,axis=(1,2)))
    diff=loss(s,x,y)-loss(z,A,B)
    check=V*((s-z)**2+z*np.sum((x-A)**2+(y-B)**2))
    err=abs(check-diff)/(1.+abs(diff))
    # The matrix loss relative to the optimum equals the Burg divergence.
    pred=np.linalg.solve(x,A)
    div=np.trace(pred)-np.linalg.slogdet(pred)[1]-2.
    def risk(H):
        return np.dot(p*kappa,np.trace(np.linalg.solve(H,P),axis1=1,axis2=2)+np.linalg.slogdet(H)[1])
    e=abs(risk(x)-risk(A)-z*div)/(1.+z*abs(div))
    w=float(g.random())
    h=mat.r1_eval(z*A,z*B,a,b,w)
    error=np.max(abs(h-z*mat.r1_eval(A,B,a,b,w)))
    assert max(err,e,error)<1.e-8 and div>=-1.e-9
    return dict(seed=seed,mass=z,loss=err,matrix=e,homogeneous=error)

def run():
    signs=[sign_check(3009176000+i)for i in range(128)]
    data=[weighted_check(3009177000+i)for i in range(128)]
    save('ends_geo_slots_sign_check',signs)
    save('ends_geo_slots_weighted_check',data)
    print({k:max(q[k]for q in signs)for k in list(signs[0])[4:]})
    print(min(q['mass']for q in data),{k:max(q[k]for q in data)for k in list(data[0])[2:]})

if __name__=='__main__':run()
