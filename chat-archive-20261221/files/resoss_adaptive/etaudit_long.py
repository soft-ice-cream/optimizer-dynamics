"""Fixed-duration convergence diagnostics for the finite nonlinear teacher.

This does not assume observation of the true initial state. The visible
reconstruction uses known static settings (except the initial state), hence is
a proof device, not an inference baseline for a hidden-conditions learner.
"""
from common import np, save, time, sys
from period_core import draws, S, njit
from period_bounded import derivatives
from period_shift import mask
from ends_feedback import bundle as original, forces
from etaudit_period import bundle as finite, carriers, AMP
from math import pi, cos, sin, sqrt, exp, ceil

SEED = 2965000000


@njit
def effective(x, m, heat, nu, shared, P):
    R = forces(x[0], x[1], m, P)
    g = np.empty(2, np.complex128)
    num = np.empty(2)
    den = np.empty(2)
    for l in range(2):
        num[l] = nu[l]*(x[l].conjugate()*R[l]).imag/heat[l]
        den[l] = nu[l]**2*abs(x[l])**2/heat[l]
    for l in range(2):
        b = num[l]/(1.+den[l]) if not shared else (num[0]+num[1])/(1.+den[0]+den[1])
        g[l] = (R[l]-1j*nu[l]*x[l]*b)/heat[l]
    return g


@njit
def natural(xp, xn, s, temp, damper, det, nu, xi, clk, shared, U, V, Y, m, tau, P):
    n, K = xi.shape[:2]
    eps = tau/K
    h = eps/S
    block = int(ceil(1./sqrt(eps)))
    count = K//block
    t = block*eps
    out = np.zeros((n, 8))
    for i in range(n):
        heat = temp[i]*damper[i]
        base = -damper[i]-.5*nu[i]**2+1j*det[i]
        gamma = np.exp(-2.*h*damper[i])
        beta = np.sqrt(temp[i]*(1.-gamma**2))
        thermal = np.sqrt(2.*h*heat)
        x = xp[i].copy() if s[i] > 0 else xn[i].copy()
        a = s[i]*AMP
        before = np.empty(2, np.complex128)
        ctrl = np.zeros(2)
        for k in range(K):
            g = effective(x, m, heat, nu[i], shared[i], P)
            for l in range(2):
                before[l] = x[l]
                ctrl[l] = sqrt(h)*nu[i, l]*(x[l].conjugate()*g[l]).imag
            if shared[i]:
                ctrl[0] += ctrl[1]
            for j in range(S):
                f = derivatives(sqrt(2.)*x[0].real, sqrt(2.)*x[1].real, m)
                for l in range(2):
                    u = thermal[l]*(g[l].conjugate()*P[l, j]).real
                    q = sqrt(2.)*x[l].real
                    p = -sqrt(2.)*x[l].imag
                    pm = gamma[l]*(p-a*h*(.5 if k == j == 0 else 1.)*f[l])+beta[l]*xi[i, k, l, j]
                    phase = 2.*pi*(1 if l == 0 else m)/S+h*det[i, l]+sqrt(h)*nu[i, l]*clk[i, k, l, j]
                    x[l] = complex(q, -pm)*complex(cos(phase), sin(phase))/sqrt(2.)
                    out[i, 0] += (U[i, k, l, j]-u)**2
                    out[i, 1] += u*xi[i, k, l, j]
                    out[i, 2] += u*u
                    if l == 0 or not shared[i]:
                        v = ctrl[l]
                        out[i, 0] += (V[i, k, l, j]-v)**2
                        out[i, 1] += v*clk[i, k, l, j]
                        out[i, 2] += v*v
            for l in range(2):
                out[i, 3] += (g[l].conjugate()*(x[l]-before[l]-eps*base[l]*before[l])).real
        # This drops the first block, so no oracle initial state is used.
        buf = np.zeros((count, 2), np.complex128)
        for r in range(count):
            for k in range(r*block, (r+1)*block):
                for l in range(2):
                    buf[r, l] += Y[i, k, l]/block
        for j in range(1, count-1):
            g = effective(buf[j-1], m, heat, nu[i], shared[i], P)
            for l in range(2):
                out[i, 4] += (g[l].conjugate()*(buf[j+1, l]-buf[j, l]-t*base[l]*buf[j-1, l])).real
        out[i, 5] = block
        out[i, 6] = count
        out[i, 7] = abs(x[0])**2+abs(x[1])**2
    return out


def metrics(d, m, tau, seed, key):
    rng = np.random.default_rng(seed)
    if key == 'period':
        b = finite(d, m, tau, rng, cap=1., details=True)
    elif key in ('exact','average'):
        b = original(d, m, tau, rng, cap=1., details=True, kind=key)
    else:
        raise ValueError(key)
    sign = b['s']
    y = np.where(sign[:, None, None] > 0., b['p'], b['a'])
    raw = natural(b['xp'], b['xn'], sign, *d[2:6], d[7], d[8], mask(d), b['heat'], b['clk'],
                 y, m, tau, carriers(m))
    info = b['info']
    h_intrinsic = AMP*(raw[:, 1]+sign*AMP*raw[:, 2])
    h_true = AMP*raw[:, 3]
    h_vis = AMP*raw[:, 4]
    h0 = b['hprior']+info[:, 0]+sign*b['shift']
    noise = d[9][..., 0]+1j*d[9][..., 1]
    delta = (b['p']-b['a'])/d[6][:, None, :]
    h = h0+.5*(noise.conj()*delta).real.sum((1, 2))
    T = np.where(sign > 0., b['Tp'], b['Ta'])
    assert np.max(abs(np.tanh(h)-T)) < 1.e-9
    logcosh = lambda x: np.logaddexp(x, -x)
    loss = logcosh(h_vis)-logcosh(h)-(h_vis-h)*T
    assert np.min(loss) > -1.e-9
    return dict(M=b['M'], M2=(b['M']-1.)**2, jac=b['hprior']**2, divergence=info[:, 2],
                u_error=raw[:, 0], u_star=raw[:, 2], u_actual=info[:, 1], sensor=b['shift']/AMP**2,
                prior_err=(info[:, 0]-h_intrinsic)**2,
                h_slow_rb=(h0-h_intrinsic)**2+b['shift'], h_slow=(h-h_intrinsic)**2,
                h_state=(h_true-h_intrinsic)**2, h_recovered=(h_vis-h_intrinsic)**2,
                h_visible=(h_vis-h)**2, T_slow=(T-np.tanh(h_intrinsic))**2,
                T_visible=(T-np.tanh(h_vis))**2, KL_visible=loss, second=T*T,
                cap=info[:, 5], end_norm=raw[:, 7])


def block(m, K, tau, n, seed, keys, stride):
    parts = {key:[] for key in keys}
    for j, i in enumerate(range(0, n, stride)):
        d = draws(min(stride, n-i), K, m, seed+3*j)
        for key in keys:
            p = metrics(d, m, tau, seed+3*j+1, key)
            parts[key].append(p)
    out = []
    for key, stats in parts.items():
        r = {k: np.concatenate([p[k] for p in stats]) for k in stats[0]}
        v = {}
        for k, q in r.items():
            x = q if k == 'M' else q*r['M']
            v[k] = x.mean()
            v[k+'_se'] = x.std(ddof=1)/np.sqrt(n)
        out.append(dict(m=m, K=K, tau=tau, eps=tau/K, seed=seed, n=n, stride=stride,
                        method=key, **v))
    return out


def run(panel):
    keys = ('average','exact') if panel == 'base' else ('period',)
    mass = 384 if panel == 'base' else 160
    rows = []
    start = time.perf_counter()
    # Adjacent methods share all natural draws. Different K use independent draws.
    for m in (3, 1):
        for j, K in enumerate((12, 24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288)):
            n = mass if K <= 1536 else (mass//2 if K <= 6144 else mass//4)
            stride = min(64, max(1, 16384//K))
            seed = SEED+100000*m+4000*j
            estimates = block(m, K, .72, n, seed, keys, stride)
            rows.extend(estimates)
            v = estimates[0]
            print(m, K, *(round(v[k], 6) for k in ('u_error','sensor','h_slow_rb','T_visible')),
                  round(time.perf_counter()-start, 2), flush=True)
            save('etaudit_long_'+panel, rows)
    return rows


if __name__ == '__main__':
    run(sys.argv[1])
