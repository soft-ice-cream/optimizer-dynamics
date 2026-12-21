"""CPU diagnostic for the continuous averaged phasor controls, fixed slow.make start.
Run: python -B resoss_rederive/mechanics/check_fifth.py
The path integrator and residual evaluator below are independent of bridge.py.
Only the leading-constant calculation uses its analytic jets.
"""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bridge

X0 = np.array([1. + 0j, .95 * np.exp(.8j)])
S, KAPPA = .70, .65
FORCE = np.array([.45, .55])
GAMMA = np.array([.12, .16])
MEAS = np.array([.13, .14])
A = -GAMMA + 1j * np.array([0., .32])
NOISE = np.sqrt(FORCE * GAMMA)
E = np.concatenate([np.eye(2), 1j * np.eye(2)])
SEED = 516923
PATHS = 3072
GRID = 32
TIMES = np.array([.04, .02, .01, .005, .0025])
DX, DR = .002, .0004


def nfield(z):
    a, b = z.T
    return (1j * KAPPA / np.sqrt(2.)) * np.column_stack((a.conj() * b, .5 * a * a))


def oracle(x, shared):
    """NF and H=sum [B,N](BF), using analytic first and second spatial jets."""
    n = len(x)
    p = {k: np.broadcast_to(v, (n,) + np.shape(v)) for k, v in
         dict(kappa=KAPPA, clock=S, gamma=GAMMA, force=FORCE, sigma=MEAS, shared=shared).items()}
    nonlin = bridge.N(x, p)
    u = bridge.jets(x, p, nonlin, 0*x, 0*x)[1]
    v = np.zeros_like(u)
    for e in np.eye(6):
        b, db = bridge.noise_field(p, x, np.tile(e, (n, 1)))
        bracket = bridge.DN(x, p, b) - db * nonlin
        v += bridge.jets(x, p, bracket, b, db * bracket)[-1]
    return np.stack((u, v))


def response_matrices(shared, step):
    # D(NF)B and D(H)B are central differences of analytic jets on the true noise directions.
    weights = [np.array([S, 2*S])] if shared else [np.array([S, 0]), np.array([0, 2*S])]
    fields = np.vstack([E*NOISE, 1j*np.array(weights)*X0])
    return (oracle(X0+step*fields, shared)-oracle(X0-step*fields, shared))/(2*step)


def predict(shared, step):
    d = response_matrices(shared, step)
    return np.sum(abs(d)**2, axis=(1, 2)) / np.array([3., 20.])


def attenuation_diagnostic(shared):
    """Leading coefficients only; changing the damping affects fifth order, not cubic."""
    old, new = response_matrices(shared, 5e-5)
    q = 0. if shared else 4*S*S
    qstar = q - np.vdot(new, old).real/np.vdot(old, old).real
    def value(q_trial):
        return float(np.linalg.norm(new + (q_trial-q)*old)**2/20)
    return dict(q=q, qstar=float(qstar), no_attenuation=value(0.),
                default=value(q), local_optimum=value(qstar))


def moment(x, r, shared, resonant, nsteps):
    """Gaussian and angular convolution of the projected moments; r near zero is extended
    analytically for the temporal stencil. All Gaussian variances stay strictly positive.
    """
    q = 0. if shared else 4*S*S
    if resonant:
        m = x
        h = r / nsteps
        def f(t, y):
            return A*y + np.exp(-q*t)*nfield(y)
        for j in range(nsteps):
            k1 = f(j*h, m)
            k2 = f((j+.5)*h, m + h*.5*k1)
            k3 = f((j+.5)*h, m + h*.5*k2)
            k4 = f((j+1)*h, m + h*k3)
            m = m + h*(k1 + 2*(k2+k3) + k4)/6
    else:
        m = x * np.exp(r*A)
    v = MEAS**2 - .5*FORCE*np.expm1(-2*GAMMA*r)
    assert (v > 0).all()
    a, b = m.T
    u = abs(a)**2 / (2*v[0])
    w = abs(b)**2 / (4*v[1])
    # f_2(a)=a^2/(2v) (u+exp(-u)-1)/u^2 with analytic continuation at u=0.
    g = np.ones_like(u)
    mask = u > .001
    g[mask] = (u[mask]+np.expm1(-u[mask]))/u[mask]**2
    y = u[~mask]
    g[~mask] = .5-y/6+y*y/24-y**3/120
    fa = (a*a/(2*v[0])) * g
    fb = b * np.sqrt(np.pi/(8*v[1])) * (i0e(w)+i1e(w))
    rot = np.exp(-2*S*S*r)
    return np.column_stack((rot*fa, rot*fb, np.exp(-q*r)*fb*fa.conj()))


def diff(fn, h, base=None):
    m, p = fn(-h), fn(h)
    mm, pp = fn(-2*h), fn(2*h)
    first = (8*(p-m) - (pp-mm))/(12*h)
    if base is None:
        return first
    second = (16*(m+p-2*base)-(mm+pp-2*base))/(12*h*h)
    return first, second


def defect(x, r, shared, resonant, nsteps, dx=DX, dr=DR):
    """Direct Stratonovich generator with 5-point centered stencils."""
    f = lambda y: moment(y, r, shared, resonant, nsteps)
    base = f(x)
    out = -diff(lambda t: moment(x, r+t, shared, resonant, nsteps), dr)
    drift = A*x+nfield(x)
    for j, e in enumerate(E):
        d1, d2 = diff(lambda h: f(x+h*e), dx, base)
        w = drift[:, j%2].real if j < 2 else drift[:, j%2].imag
        out += w[:, None]*d1 + .5*NOISE[j%2]**2*d2
    weights = [(S, 2*S)] if shared else [(S, 0.), (0., 2*S)]
    for c in weights:
        _, d2 = diff(lambda h: f(x*np.exp(1j*h*np.array(c))), dx, base)
        out += .5*d2
    return out


def residuals(x, r, shared, nsteps, dx=DX, dr=DR):
    old = diff(lambda h: moment(x+h*nfield(x), r, shared, False, 1), dx)
    new = defect(x, r, shared, True, nsteps, dx, dr)
    return np.stack((old, new))


def consistency(shared):
    rng = np.random.default_rng(27652)
    x = X0 + .05*(rng.normal(size=(32, 2))+1j*rng.normal(size=(32, 2)))
    r = TIMES[0]
    ref = oracle(x, shared)
    vals = residuals(x, r, shared, 2)
    alt = residuals(x, r, shared, 2, DX/2, DR/2)
    observed = diff(lambda t: defect(x, t, shared, True, 2), .001)
    return dict(old_pde_max=float(abs(vals[0]-defect(x, r, shared, False, 1)).max()),
                new_zero_max=float(abs(defect(x, 0., shared, True, 2)).max()),
                new_r_derivative_max=float(abs(observed-ref[1]).max()),
                stencil_refinement_max=float(abs(vals-alt).max()),
                coefficient_refinement_max=float(abs(predict(shared, 1e-4)-predict(shared, 5e-5)).max()))


def integrate(incs, T, shared, nsteps):
    """Stratonovich clock removed by rotation. Additive innovations are driven by a
    standard Brownian motion independent of the clocks in the rotating frame.
    Heun path approximation in that frame. Trapezoidal integration of actual defects.
    """
    n, m, _ = incs.shape
    dt = T / n
    u = np.broadcast_to(X0, (m, 2))
    rot = np.ones_like(u)
    theta = np.zeros((m, 2))
    total = np.zeros((2, m, 3), complex)

    def f(y, w):
        return A*y + w.conj()*nfield(w*y)

    for j in range(n+1):
        x = rot*u
        weight = .5 if j in (0, n) else 1.
        total += weight * residuals(x, (n-j)*dt, shared, nsteps)
        if j == n:
            break
        g = incs[j]*np.sqrt(T)
        theta += g[:, [4, 4] if shared else [4, 5]] * np.array([S, 2*S])
        rot1 = np.exp(1j*theta)
        y = u + (g[:, :2]+1j*g[:, 2:4])*NOISE
        k1 = f(u, rot)
        u = y + .5*dt*(k1+f(y+dt*k1, rot1))
        rot = rot1
    return dt*total


def summarize(z, T, coeff):
    means = z.mean(axis=1, keepdims=True)
    energy = (abs(z-means)**2).sum(axis=2)
    v = energy.sum(axis=1)/(z.shape[1]-1)
    se = energy.std(axis=1, ddof=1)/np.sqrt(z.shape[1])
    return dict(T=float(T), trace=v.tolist(), approx_se=se.tolist(),
                over_prediction=(v/(coeff*T**np.array([3, 5]))).tolist())


def main():
    rng = np.random.default_rng(SEED)
    fine = rng.normal(size=(GRID, PATHS, 6))/np.sqrt(GRID)
    coarse = fine[::2]+fine[1::2]
    data = dict(seed=SEED, paths=PATHS, n_fine=GRID, n_coarse=GRID//2, dx=DX, dr=DR,
                order=['old', 'new'], initial=[[z.real, z.imag] for z in X0],
                s=S, kappa=KAPPA, gamma=GAMMA.tolist(), delta=A[1].imag,
                force=FORCE.tolist(), sigma=MEAS.tolist(), cases=[])
    for shared in (True, False):
        coeff = predict(shared, 5e-5)
        checks = consistency(shared)
        print('shared', shared, 'leading', coeff, checks, flush=True)
        case = dict(shared=shared, leading=coeff.tolist(), checks=checks,
                    damping_at_leading_order=attenuation_diagnostic(shared), fine=[], coarse=[])
        data['cases'].append(case)
        for T in TIMES:
            for name, steps, incs in [('fine', 2, fine), ('coarse', 1, coarse)]:
                y = integrate(incs, T, shared, steps)
                row = summarize(y, T, coeff)
                case[name].append(row)
            print(shared, T, case['fine'][-1], flush=True)
        for name in ('fine', 'coarse'):
            values = np.array([row['trace'] for row in case[name]])
            case[name+'_slope'] = np.polyfit(np.log(TIMES), np.log(values), 1)[0].tolist()
            case[name+'_slope_last3'] = np.polyfit(np.log(TIMES[-3:]), np.log(values[-3:]), 1)[0].tolist()
        v = np.array([row['trace'] for row in case['fine']])
        u = np.array([row['trace'] for row in case['coarse']])
        case['max_refinement_relative'] = (abs(u/v-1)).max(axis=0).tolist()
        print(case['fine_slope'], case['fine_slope_last3'], case['max_refinement_relative'], flush=True)
    (HERE/'fifth.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
