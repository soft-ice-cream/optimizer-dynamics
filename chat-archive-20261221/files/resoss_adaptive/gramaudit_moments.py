"""Independent one-dimensional integration of static Gram information.

No neural training. All prior factors are separated explicitly. An adaptive
quadrature and Gauss-Legendre rules are compared against the original tensor
integral. Seed block 3180M is reserved for microstep feature checks.
"""
from common import np, save
from scipy.integrate import quad
from scipy.special import roots_legendre
from functools import lru_cache
from gram_control import prior, constants, integrated
from posterior_gate import AMP

SEED = 3180000000
SIG_LO, SIG_HI = .018, .16


def contrasts(K):
    # Orthogonalize against both the mean and the centered slope.
    if K < 4:
        raise ValueError('cubic contrast requires at least four readings')
    x = (np.arange(K)-.5*(K-1))/K
    c = (3.*K*K-7.)/(20.*K*K)
    a = x/np.sqrt(K)
    g = x*(x*x-c)/np.sqrt(K)
    beta = lambda u: np.r_[np.cumsum(u[:0:-1])[::-1], 0.]
    return a, g, beta(a), beta(g)


def exact_contrasts(K):
    P = (1.-1./K**2)*(1.-4./K**2)*(1.-9./K**2)
    return ((1.-1./K**2)/12., (1.-1./K**4)/120.,
            P/2800., -P/16800., P*(1.+11./K**2)/252000.)


@lru_cache(None)
def scalar(axis, power, count, order):
    # power is the exponent of an action, or the exponent of the standard
    # deviation (not its square). Each uniform factor is integrated on [0,1].
    def f(u):
        if axis <= 2:
            r = .45+1.4*u
            z = (r-1.15)/.4
        else:
            r = SIG_LO+(SIG_HI-SIG_LO)*u
            z = 1.6*np.log(r/.07)
        return r**power*np.tanh(z)**count
    if order is None:
        return quad(f, 0., 1., epsrel=2.e-13, epsabs=1.e-12, limit=100)[0]
    x, w = roots_legendre(order)
    return .5*(w@f(.5*(x+1.)))


def tensor(power, order):
    v = np.ones((5, 5))
    i = np.arange(5)
    for k, p in enumerate(power, start=1):
        multiplicity = np.add.outer((i==k).astype(int), (i==k).astype(int))
        z = np.array([scalar(k, p, a, order) for a in (0, 1, 2)])
        v *= z[multiplicity]
    return v


@lru_cache(None)
def terms(m, order=None):
    c = 2.**(-m-1)
    D = (.055+.22)*(.18+.75)/4.
    speed = (1.75**3-.5**3)/(3.*(1.75-.5))
    def matrix(a,b,s,u):
        return tensor((a,b,s,u), order)
    I = c*(m*m*matrix(m-1,1,-2,0)+matrix(m,0,0,-2))
    P = c*D*(m*m*matrix(m-1,1,-4,0)+matrix(m,0,0,-4))
    P += .5*c*m*m*speed*(matrix(m,1,-4,0)+matrix(m,1,0,-4)+matrix(m,1,-2,-2))
    return I, P


def exact_prior(K, m, la, order=None):
    C = (1.-1./K**2)/12.
    H = (1.-1./K**4)/120.
    I, U = terms(m, order)
    return C*I+la*H*U, AMP*C/3.*I[:, 0]


def main():
    rows = []
    for m in (1, 2, 3):
        I, U = terms(m)
        for order in (12, 16, 20, 24, 32, 48, 64):
            a, b = terms(m, order)
            diff = lambda x, y: np.linalg.norm(x-y)/np.linalg.norm(x)
            h = g = ''
            if order <= 32:
                p, q = integrated(m, order)
                h, g = diff(I,p), diff(U,q)
            rows.append(dict(m=m, order=order, Ierr=diff(I,a), Uerr=diff(U,b),
                             tensorI=h, tensorU=g, Imin=np.linalg.eigvalsh(I)[0],
                             Umin=np.linalg.eigvalsh(U)[0]))
    save('gramaudit_quadrature', rows)
    print('orders 24 & 48',[(r['m'],r['order'],r['Ierr'],r['Uerr']) for r in rows
                             if r['order'] in (24,48)],flush=True)
    rows=[]
    for K in (4,5,8,12,16,48,192,512,1024,2048):
        a,c,b,d=contrasts(K)
        C,H,L,J,W=exact_contrasts(K)
        err=max(abs(a.sum()),abs(c.sum()),abs(a@c),abs(a@a-C),abs(c@c-L),
                abs(b@b/K**2-H),abs(b@d/K**2-J),abs(d@d/K**2-W))
        assert err < 1.e-12
        for m in (1,2,3):
            I,U=terms(m)
            for la in (.0003,.1,1.,8.64):
                M,B=exact_prior(K,m,la)
                w=np.linalg.solve(M,B)
                for p in (1,5):
                    t=np.linalg.solve(M[:p,:p], B[:p])
                    lower=-la*J*t@U[:p,0]
                    y=np.linalg.solve(np.linalg.inv(U[:p,:p])+
                               la*H/C*np.linalg.inv(I[:p,:p]),np.eye(p)[0])
                    ident=abs(t@U[:p,0]-AMP*y[0]/3.)
                    assert lower>0 and ident/(1.+abs(t@U[:p,0]))<1.e-11
                    rows.append(dict(m=m,K=K,la=la,p=p,contrast=err,J=J,
                                  witness=lower,identity=ident,mineig=np.linalg.eigvalsh(M[:p,:p])[0],
                                  maximum=np.linalg.eigvalsh(M[:p,:p])[-1]))
    save('gramaudit_contrasts', rows)
    print('contrast',max(v['contrast'] for v in rows), 'minimum positive witness',
          min(v['witness'] for v in rows),flush=True)


if __name__ == '__main__':
    main()
