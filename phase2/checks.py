"""Checks independent of the neural runs. Use literal updates and phase integration."""
import itertools
import math
import numpy as np
from phase2.audit import save

def effect():
    # Conditional expectation at a single slow state. Same phases and inputs in all comparisons.
    H = np.array([[3., -np.sqrt(2)], [-np.sqrt(2), 6.]])
    S = np.array([.5, .25])
    V = np.array([1., 9.])
    u = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)
    freq = np.array([1., np.sqrt(2)])
    assert np.allclose((H*np.sqrt(S)[:, None])*np.sqrt(S), (u*freq**2)@u.T)
    cycle = np.arange(24)*(2*math.pi/24)
    points = np.array(list(itertools.product(cycle, cycle, (-.5,.5), (-np.sqrt(7.5), np.sqrt(7.5)))))
    q = ((np.cos(points[:, :2])*np.sqrt(.5)/freq)@u.T)*np.sqrt(S)
    p = ((-np.sin(points[:, :2])*np.sqrt(.5))@u.T)/np.sqrt(S)
    g = q@H+points[:, 2:]
    assert np.allclose((g**2).mean(0), V)
    def modal_energy(x, y, s):
        t = np.sqrt(s)
        w2, U = np.linalg.eigh((H*t[..., :, None])*t[..., None, :])
        velocities = np.einsum('...ij,...i->...j', U, t*y)
        coords = np.einsum('...ij,...i->...j', U, x/t)
        return .5*(velocities**2+w2*coords**2)
    init = modal_energy(q,p,S)
    assert np.max(abs(init-.25)) < 2e-15
    out = []
    for b, delta in [(1., d) for d in (.1, .01, .001, .0001)]+[(.01, np.sqrt(.1))]:
        h = delta*delta
        vf = V+b*h*(g*g-V)
        sf = 1/(np.sqrt(vf)+1)
        pn = (1-h)*p-delta*g
        def drift(s):
            x = (1-h)*q+delta*s*pn
            return np.mean(modal_energy(x,pn,s)-init,axis=0)/h
        live, constant = drift(sf), drift(S)
        target = b*np.array([17.,-14.])/384
        if delta == .001:
            assert max(abs(live-target)) < 3e-6
        if delta == .0001:
            assert max(abs(live-target)) < 4e-8
        if b == .01:
            assert live[1] > 0 and live[1] < constant[1] and target[1] < 0
        for i in (0,1):
            out.append(dict(b=b,delta=delta,mode=i,live=live[i],fixed=constant[i],
                            contrast=live[i]-constant[i],limit=target[i]))
    return out


def schedule():
    # Bound and exact scalar impulse with bias correction. No model weights are needed.
    beta, b = .9, .999
    peak = .001
    upper = (33/225)*(1-beta**32)/(1-beta**33)/math.sqrt(1-(1-b)/(1-b**33))
    c = 1/(1+1e-8)
    full = ext = fixed = 0.
    for t in range(33,49):
        j = t-33
        eta = peak*t/225
        mp = (1-beta)*beta**j/(1-beta**t)
        vp = (1-b)*b**j/(1-b**t)
        native = c*(mp-c*vp)
        full += eta*native
        ext += eta*c*mp
        fixed += peak*33/225*c*(1-beta)*beta**j/(1-beta**33)
    assert native < 0 and 0 < full < fixed < ext and .14844 < upper < .14846
    print("schedule cap", upper, "linear gradient response", full, ext, fixed)


def finite_identity():
    # Pathwise work, with varying diagonal metric, noncommuting H and no exogenous simplification.
    rng = np.random.default_rng(334707)
    largest = 0.
    for _ in range(1000):
        q,m,xi = rng.normal(size=(3,3))
        h = rng.normal(size=(3,3))
        H = h.T@h
        s,t = rng.uniform(.05,1.,size=(2,3))
        A,D = rng.uniform(.7, 1., size=2)
        c = 1-A
        def F(x, y, S):
            return (c*x@H@x+(A-D)*(x@y)+c*x@H@(S*y)+A*y@(S*y))/2
        mp = A*m+c*(H@q+xi)
        qp = D*q-t*mp
        frozen = (A*D*F(q,m,s)+.5*c*D*((A-D)*q+2*A*s*m+c*s*(H@q))@xi
                  +.5*c*c*D*xi@(s*xi))
        work = .5*D*(A*m+c*xi)@((t-s)*mp)
        largest = max(largest,abs(F(qp,mp,t)-frozen-work))
        skew = np.block([[np.zeros((3,3)),np.eye(3)],[-np.eye(3),np.zeros((3,3))]])
        M = np.block([[D*np.eye(3),np.diag(s)],[np.zeros((3,3)),np.eye(3)]])
        M = M @ np.block([[np.eye(3),np.zeros((3,3))],[-c*H,A*np.eye(3)]])
        assert np.linalg.norm(M.T@skew@M-A*D*skew) < 1e-11
    print("modified energy maximum error", largest)
    assert largest < 1e-11


def powers():
    rows = []
    a, d, lam, eta, v0, E0 = 1., .1, 1.7, .8, 1.1, 1.2
    for n in (2,4):
        for b in (1., (a+d)*(5*n-2)/(n-1), 10.):
            for inv_delta in (16,64,256):
                delta = 1/inv_delta
                h = delta**2
                # Initial positions sample the energy shell. Uniform time sampling is unnecessary.
                theta = np.arange(8)*np.pi/4
                q = (n*E0/(a*lam))**(1/n)*np.cos(theta)
                v = np.full_like(q,v0)
                p = np.where(np.arange(8)<4,1.,-1.)*np.sqrt(
                    np.maximum(0.,2*(E0-a*lam*q**n/n)*np.sqrt(v)/eta))
                for _ in range(inv_delta**2):
                    grad = lam*q**(n-1)
                    p = (1-a*h)*p-a*delta*grad
                    v = (1-b*h)*v+b*h*grad**2
                    q = (1-d*h)*q+delta*eta*p/np.sqrt(v)
                E = a*lam*q**n/n+eta*p**2/(2*np.sqrt(v))
                values = ((n+2)/(2*n)*np.log(E/E0)
                          +(n+2)/(4*(5*n-2))*np.log(v/v0))
                trend = -(a+d)+b*(n-1)/(5*n-2)
                err = max(abs(values-trend))
                if inv_delta == 256:
                    assert err < .04
                rows.append(dict(n=n,b=b,inverse_delta=inv_delta,trend=trend,
                                 mean=values.mean(),max_error=err))
    return rows


def reshuffling():
    # Complete small-population enumeration. Complex notation represents real quadratures.
    xs = np.array([-2.,-1.,0.,1.,2.])
    m = len(xs)
    perm = np.array(list(itertools.permutations(xs)))
    beta = .9
    for phi in (.001, .3, .8, math.pi/2, 2.72):
        g = np.exp((.5*np.log(beta)+1j*phi)*np.arange(m))
        ratio = np.mean(abs(perm@g)**2)/(np.sum(abs(g)**2)*np.mean(xs**2))
        ref = (m-abs(g.sum())**2/np.sum(abs(g)**2))/(m-1)
        assert abs(ratio-ref) < 1e-13
    for n in (32,225):
        g = np.sqrt(.9)**np.arange(n)
        print("RR lower bound", n, (225-g.sum()**2/(g@g))/224)
    # Limit of the covariance of one demodulated epoch, equal to the average bracket per slow time.
    m = 100000
    for off in (0.,m**(-.5)):
        delta=(1+off)/m
        h=m*delta**2
        rho=math.sqrt(1-delta**2)
        # sin(phi/2) formula avoids subtraction near cos(phi)=1.
        phi=2*math.asin(math.sqrt(((delta*math.pi)**2-(1-rho)**2)/(4*rho)))
        g = np.exp((np.log(rho)+1j*phi)*np.arange(m))
        z = g-g.mean()
        trace = np.vdot(z,z).real/(m-1)
        pseudo = (z@z)/(m-1)*np.exp(-2j*m*phi*np.arange(1,1+int(1/h))).mean()
        print("RR half-cycle", off, trace, abs(pseudo))
        if not off:
            assert abs(abs(pseudo)-4/math.pi**2)<.0001 and abs(trace-(1-4/math.pi**2))<.0001
        else:
            assert abs(pseudo)<.002


if __name__ == "__main__":
    schedule()
    finite_identity()
    reshuffling()
    save("signed_modes",effect())
    save("powers",powers())
