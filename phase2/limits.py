"""Small CPU checks for the joint action / denominator limit. See MECHANISM.md."""
import math
import numpy as np
from phase2.audit import save

BASE, SMOOTH, MATCH = range(3)
METHODS = ("base", "smooth", "matched")
A, D, LAM, EPS, ETA = 1., .05, 2., .1, 1.
E0, V0 = 1., .5


def s(v):
    return ETA/(np.sqrt(v)+EPS)


def slope(v):
    return -1/(2*np.sqrt(v)*(np.sqrt(v)+EPS))  # derivative of log S


def ode(b, n=2048):
    """Deterministic averaged systems, RK4 on slow time [0,1]."""
    def fun(x):
        e, v, cost = x
        c = np.array([.5, 1., 1.])
        return np.stack((-(A+D)*e + .5*b*slope(v)*e*(c*LAM*e/A-v),
                         b*(LAM*e/A-v), e/(2*A)))
    h = 1/n
    x = np.array([[E0]*3, [V0]*3, [0.]*3])
    for _ in range(n):
        k1 = fun(x)
        k2 = fun(x+.5*h*k1)
        k3 = fun(x+.5*h*k2)
        k4 = fun(x+h*k3)
        x += h*(k1+2*(k2+k3)+k4)/6
    return x


def simulate(steps, b, sigma):
    """Mature AdamW. Rademacher perturbations. No fitting to simulation outputs."""
    paths = 128 if sigma == 0 else 1024
    rng = np.random.default_rng(3160000+steps+int(10000*b))
    tau = 1./steps
    delta = math.sqrt(tau)
    r = delta**1.5
    w = b*tau
    w2 = 1/(1/w-1/r+1)
    assert 0 < w2 < 1 and math.isclose(1/w-1, 1/w2+1/r-2, rel_tol=1e-12)
    weights = np.array([w, w, w2])[:, None]
    phi = (np.arange(paths)+.5)*(2*np.pi/paths)
    q = np.tile(np.sqrt(2*E0/(A*LAM))*np.cos(phi), (3, 1))
    p = np.tile(-np.sqrt(2*E0/s(V0))*np.sin(phi), (3, 1))
    v = np.full_like(q, V0)
    z = np.full_like(q, V0)
    costs, mart, common, extra = [np.zeros_like(q) for _ in range(4)]
    for n in range(steps):
        S = s(v)
        R = slope(v)
        energy = (A*LAM*q*q+S*p*p)*.5
        costs += tau*.5*LAM*q*q
        xi = sigma*(2*rng.integers(0, 2, size=paths)-1) if sigma else 0.
        mart -= delta*A*S*p*xi
        common += tau*(-(A+D)*energy+.5*A*A*S*sigma**2
                       + .5*b*R*energy*(sigma**2-v+LAM*energy/A))
        extra -= tau*.25*b*R*LAM*energy**2/A
        g = LAM*q+xi
        p = (1-A*tau)*p-A*delta*g
        z[0] = g[0]**2
        z[1:] += r*(g[1:]**2-z[1:])
        v += weights*(z-v)
        q = (1-D*tau)*q+delta*s(v)*p
    end = .5*(A*LAM*q*q+s(v)*p*p)
    residual = end-E0-mart-common
    assert np.isfinite(residual).all() and np.min(extra) > 0
    results = []
    for k, name in enumerate(METHODS):
        gain = costs[BASE]-costs[k]
        target = int(k == BASE)
        results.append(dict(steps=steps, delta=delta, b=b, sigma=sigma, method=name,
                            cost=costs[k].mean(), gain=gain.mean(), gain_pct=100*gain.mean()/costs[0].mean(),
                            paired_se=float(gain.std(ddof=1)/np.sqrt(paths)) if sigma else 0.,
                            final_E=end[k].mean(), omitted=extra[k].mean(),
                            coefficient=residual[k].mean()/extra[k].mean(),
                            rms_residual=np.sqrt(np.mean((residual[k]-target*extra[k])**2))))
    return results


def modes(H, v, a, eps, eta):
    S = eta/(np.sqrt(v)+eps)
    t = np.sqrt(S)
    eig, u = np.linalg.eigh(a*t[:, None]*H*t[None, :])
    assert min(eig) > 0
    return S, np.sqrt(eig), u


def modal_quadrature():
    """Independent finite differences of the instantaneous action at FIXED q,p."""
    H = np.array([[2., .45], [.45, 1.3]])
    v = np.array([.64, .01])
    diag = np.array([.49, .8])
    E = np.array([.3, .6])
    a, b, eta, eps = 1., .3, .4, .2
    S, freq, u = modes(H, v, a, eps, eta)
    B = ((u**2).T/(4*eta*np.sqrt(v))) @ (u**2)
    own = b*np.diag(B)*freq*E**2/(2*a*a)
    cross = np.zeros(2)
    for i in (0, 1):
        j = 1-i
        cross[i] = 4*b*B[i,j]*freq[i]*freq[j]**2*E[i]*E[j]/(a*a*(freq[j]**2-freq[i]**2))
    assert abs(freq@cross) < 1e-13 and cross[0] > 0
    def J(q, p, y):
        sy, w, z = modes(H, y, a, eps, eta)
        return ((z.T@(q/np.sqrt(sy)))**2*w + (z.T@(p*np.sqrt(sy)))**2/w)/2
    grid = np.arange(24)*2*np.pi/24
    out = []
    for x in grid:
        for y in grid:
            q = np.sqrt(S)*(u@(np.sqrt(2*E)*np.cos([x,y])/freq))
            p = (u@(-np.sqrt(2*E)*np.sin([x,y])))/np.sqrt(S)
            dv = b*((H@q)**2+diag-v)
            h = 1e-6
            tangent = (-J(q,p,v+2*h*dv)+8*J(q,p,v+h*dv)
                       -8*J(q,p,v-h*dv)+J(q,p,v-2*h*dv))/(12*h)
            out.append(tangent)
    check = np.mean(out, axis=0)
    print("frequencies", freq, "self", own, "cross", cross, "numeric", check)
    assert np.max(abs(check-own-cross)) < 1e-8
    return [dict(mode=i, omega=freq[i], own=own[i], exchange=cross[i],
                 numeric=check[i], error=check[i]-own[i]-cross[i]) for i in range(2)]


def resonant_quadrature():
    """At 1:3 resonance, compare full-period integrals at different phase locks."""
    H = np.array([[10., -8*np.sqrt(2)], [-8*np.sqrt(2), 20.]])
    v = np.array([1., 9.])
    U = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)
    S, w, _ = modes(H,v,1,1,1)
    assert np.allclose(w,[1,3])
    for angle in (0., np.pi/2, np.pi):
        grads = []
        for t in 2*np.pi*np.arange(128)/128:
            phases = np.array([t, 3*t+angle])
            q = np.sqrt(S)*(U@(np.cos(phases)/w))
            p = (U@(-np.sin(phases)))/np.sqrt(S)
            dv = (H@q)**2-v
            def action(z):
                T, r, V = modes(H, v+z*dv,1,1,1)
                return .5*((V.T@(q/np.sqrt(T)))**2*r+(V.T@(p*np.sqrt(T)))**2/r)
            h = 1e-6
            grads.append((action(h)-action(-h))/(2*h))
        val = np.mean(grads,0)
        print("1:3", angle, val)
        assert np.allclose(val, [(20-7*np.cos(angle))/192, np.cos(angle)/192], atol=1e-8, rtol=0)


def main():
    save("modes", modal_quadrature())
    resonant_quadrature()
    values, limits = [], []
    for b in (.5, .01):
        target = ode(b)
        assert np.max(abs(target-ode(b, 1024))) < 5e-11
        print("zero noise ODE", b, target)
        assert target[2,0] > target[2,1] == target[2,2]
        for i, name in enumerate(METHODS):
            limits.append(dict(b=b, method=name, final_E=target[0,i], v=target[1,i],
                               cost=target[2,i], gain_pct=100*(1-target[2,i]/target[2,0])))
        for sigma in (0., .5):
            steps = ([10] if b == .01 else [])+[m*m for m in (8, 16, 32, 64, 128)]
            if not sigma:
                steps.append(256**2)
            for n in steps:
                rows = simulate(n,b,sigma)
                values.extend(rows)
                print("b", b, "sigma", sigma, "steps", n, "gain %",
                      [round(row["gain_pct"],5) for row in rows],
                      "drift coeff", [round(row["coefficient"],5) for row in rows], flush=True)
    save("mechanism", values)
    save("limit", limits)


if __name__ == "__main__":
    main()
