"""A deliberately conservative, pointwise log bound for arbitrary endpoints.

The interpolated line segment in physical origin and scale matrices is only a
proof device. Calculate a derivative envelope relative to the outer Student t.
Archived development observations are read solely to check the frozen bound.
"""
from common import np, ROOT, save
from gateaudit_tv import OLD, GRIDS, GUARD, SAT, I, old_data, predicted, unpack, mv, quad
from numpy.polynomial import Polynomial
from math import sqrt, exp

ONE = Polynomial([1.])
R = Polynomial([0.,1.])
C = (R**3+5.*R)/6.


def envelope(poly):
    # Supremum of phi(z)*poly(||z||)/g(z), bounded monomial by monomial.
    coeff = ((ONE+R**2/4.)**4*poly).coef
    assert np.min(coeff)>=0.
    return (2./3.)*sum(v*(i/exp(1.))**(.5*i) for i,v in enumerate(coeff))


def gaussian(poly,slope,param):
    return np.array([envelope(poly),envelope(slope),envelope(slope*R),envelope(param)])


G = gaussian(ONE,R,0.*ONE)
S = np.array([1.,2.,8.,0.])
O = gaussian(SAT*ONE,SAT*R,C)
O1 = gaussian(0.*ONE,(R**2+2.)/2.,0.*ONE)
P0 = 1.+6.*C**2
P1 = P0*R+(sqrt(3.)+12.*C)*(R**2+2.)/2.
PT = (1.+sqrt(3.)*C)*C+P0/(2.*sqrt(3.))
P = gaussian(P0,P1,PT)


def physical(E,u,W,T):
    L = np.linalg.inv(W)
    o = E+mv(L,u)
    U = L@np.linalg.cholesky(I+u[:,:,None]*u[:,None,:])
    return [(E,L),(o,L),(o,sqrt(.78)*L),(E,2.*L),(o,U)]


def majorant(q,q0):
    o,B = q
    p,A = q0
    det = lambda l: np.prod(np.diagonal(l,axis1=1,axis2=2),axis=1)
    det0 = np.minimum(det(B),det(A))
    t = np.maximum(quad(B),quad(A))
    r = 1.+np.maximum(quad(o),quad(p))/4.+t
    inv = (t/3.)**1.5/det0
    a = inv*np.sqrt(quad(B-A))
    b = inv*np.sqrt(quad(o-p))
    return r**4/det0,a,b


def worst(F,Q,w,prior):
    n,m,dim = F.shape
    f,g = (unpack(a.reshape(-1,dim)) for a in (F,Q))
    p,q = physical(*f),physical(*g)
    mh = np.sqrt(np.maximum(quad(f[-1]),quad(g[-1])))
    dt = np.sqrt(quad(f[-1]-g[-1]))
    obs = [majorant(v,z) for v,z in zip(p,q)]
    def cap(idx,coef,extra=False):
        r,a,b = obs[idx]
        e = (2.*coef[0]+coef[2])*a+coef[1]*b+coef[3]*dt
        if extra:
            e += mh*(O1[1]*b+O1[2]*a)
        return r*np.minimum(coef[0],e)
    each = np.column_stack([cap(0,G),cap(1,G),cap(1,O,True),cap(1,P),
                            cap(2,O,True),cap(3,G),cap(0,S),cap(4,G)])
    t = np.einsum('nmj,nj->nm',each.reshape(n,m,8),w)@prior
    return np.log1p((1.-GUARD)/GUARD*t)


def main():
    rows = []
    for k in OLD:
        for ids in np.split(np.arange(24),3):
            f,w,_,_,p = old_data(k,ids)
            bound = np.column_stack([worst(f,predicted(f,m),w,p) for m in GRIDS])
            with np.load(ROOT/'curve_refined'/f'{k}_00.npz',allow_pickle=False) as h:
                actual = abs(h['error'][ids])
            assert np.all(actual<=bound+1.e-10)
            for i,index in enumerate(ids):
                for j,m in enumerate(GRIDS):
                    rows.append(dict(group=k,index=index,m=m,uniform=bound[i,j],observed=actual[i,j]))
        print('pointwise',k,flush=True)
    save('gateaudit_tv_uniform',rows)


if __name__=='__main__':
    main()
