"""Independent truncated-power-series audit of the resonant and full dynamics.

No parent derivative, impulse or moment kernel enters the reference calculation.
Each number has a leading axis of length three storing the coefficients of
1, eta, eta^2. Directions use the full standard innovation basis and ten
additional contractions, with explicit projection of the clock bridge.
"""
from common import np, save
from gate_experts import SPEC, physical, bank, base_state, micro, slow, draws, prepare, slow_normal
from phaseop_tangent import _micro
from gate_discrete import snap
from skew_training import first

S = 32
SQ = np.sqrt(2.)
BASE = 3182851100


def embed(z, n):
    a = np.zeros((3, n, 2), complex)
    a[0] = z
    return a


def real(z):
    return np.stack([z.real, z.imag], -1).reshape(*z.shape[:-1], 4)


def mul(v, w):
    return np.stack([v[0]*w[0], v[0]*w[1]+v[1]*w[0], v[0]*w[2]+v[1]*w[1]+v[2]*w[0]])


def power(x, n):
    assert n >= 0
    y = np.zeros_like(x)
    y[0] = 1.
    for _ in range(n):
        y = mul(y, x)
    return y


def valid_power(x, a):
    # Only used for a strictly positive argument.
    p = x[0]**a
    r = x[1] / x[0]
    return np.stack([p, a*p*r, a*p*(x[2]/x[0] + .5*(a-1.)*r**2)])


def clipped_jets(x):
    side = np.sign(x[0])
    excess = side*x
    excess[0] -= 4.
    outer = excess[0] > 0.
    excess = np.where(outer[None], excess, 0.)
    g = power(excess, 4)
    g[0] += 1.
    limited = mul(excess, valid_power(g, -.25))
    limited[0] += 4.
    return np.where(outer[None], side * limited, x), valid_power(g, -1.25)


def force(x, m):
    # Differentiate the scalar bounded potential before expanding paths.
    a, da = clipped_jets(SQ * x[..., 0].real)
    b, db = clipped_jets(SQ * x[..., 1].real)
    h = power(a, m-1)
    return np.stack([m * mul(h, mul(da, b)), mul(h, mul(a, db))], -1)


def fields(d):
    dt = d.tau / (S*d.K)
    gamma = np.asarray(d.gamma)
    g = np.exp(-2. * dt * gamma)
    b = d.heat * np.sqrt(np.asarray(d.temperature) * (-np.expm1(-4.*dt*gamma)))
    return dt, g, b, np.array([1., d.m])


def full(z, t, d, increments, dirs, thermal_only=False, observed=None):
    # Lab frame given deterministic clock increments. The clock innovation
    # has an independent N-vector before subtraction of its sample mean.
    n = len(dirs)
    N = S*d.K
    e = dirs[:, :2*N].reshape(n, d.K, 2, S).swapaxes(2, 3).reshape(n, N, 2)
    dt, g, b, omega = fields(d)
    dc = np.zeros((n, N))
    if not thermal_only:
        w = dirs[:, 2*N:]
        dc = d.nu * np.sqrt(dt) * (w - w.mean(1, keepdims=True))
    if observed is not None:
        obs = observed.swapaxes(1, 2).reshape(N, 2)
    x = embed(z, n)
    peak = 0.
    for j, shift in enumerate(increments):
        peak = max(peak, SQ * np.max(abs(x[0, 0].real)))
        angle = (2.*np.pi/S + shift) * omega + np.array([0., dt*d.detune])
        rot = np.exp(1j*angle)
        y = g * (x.imag + dt*t*force(x, d.m)/SQ)
        y[1] -= b * e[:, j] / SQ
        if observed is not None:
            y[0] -= b * obs[j] / SQ
        v = (x.real + 1j*y)*rot
        w = 1j * dc[:, j, None] * omega
        v[2] += w*(v[1] + .5*w*v[0])
        v[1] += w*v[0]
        x = v
    return real(x*np.exp(-1j*increments.sum()*omega)), peak


def averaged(z, t, d, dirs, angles=128):
    # Independently integrate the averaged velocity over all carrier angles.
    # This also verifies the resonant closed form inside the unsaturated tube.
    dt, g, b, omega = fields(d)
    beta = 2.*np.pi*np.arange(angles)/angles
    rot = np.exp(1j*beta[:, None]*omega)
    def drift(x):
        u = x[:, :, None, :] * rot
        deterministic = x * (-np.array(d.gamma) + 1j*np.array([0.,d.detune]))
        return deterministic + 1j*t*np.mean(force(u,d.m)*rot.conj(), axis=2)/SQ
    G = dirs.reshape(len(dirs), d.K, 2, 2)
    kicks = (G[..., 0] + 1j*G[..., 1])*(np.sqrt(S)*b/2.)
    h = dt*S
    x = embed(z, len(dirs))
    for j in range(d.K):
        x[1] += .5*kicks[:,j]
        x = x + h*drift(x+.5*h*drift(x))
        x[1] += .5*kicks[:,j]
    return real(x)


def statistics(fn, dim):
    f = fn(np.eye(dim))
    A = f[1]
    B = f[2].sum(0)
    V = A.T @ A
    # Recover all mixed third moments M_ijk by polarization of the
    # coefficient of eta^2 in the four endpoint-directed directions.
    i, j = np.triu_indices(4, 1)
    D = np.vstack([A.T, A.T[i]+A.T[j]])
    q = fn(D)[2]
    M = np.empty((4,4,4))
    for l in range(4):
        M[:,l,l] = 2.*q[l]
    for a, (u,v) in enumerate(zip(i,j)):
        M[:,u,v] = M[:,v,u] = q[a+4] - q[u] - q[v]
    T = M + M.swapaxes(0,1) + M.transpose(1,2,0)
    return A, f[0,0], V, B, T


def distance(x, y):
    return np.max(abs(x-y)) / (1.+np.max(abs(x)))


def moment_errors(js, orig):
    return dict(zip(('center', 'covariance', 'bias', 'third'),
                    (distance(x, y) for x,y in zip(js[1:], orig))))


def controls(z, t, d, seed, avg, jac, angle, e, c, increments):
    dt, _, _, omega = fields(d)
    N = d.K*S
    lam = np.array([angle])
    E,V,B = base_state(z[None], t[None], d, lam)
    L = np.linalg.cholesky(V[0])
    q = physical(z[None], t[None], e, c, d)
    aux = prepare(z[None], t[None], d)
    g, R = slow_normal(aux, q, c, d)
    p, m, C = _micro(real(z[None]), t[None], e, c, *d.factors, dt, d.nu, d.detune, d.m)
    # Each real standardized cycle innovation is a sum of impulse directions
    # with clock angle BEFORE the kick. Build the map directly.
    prev = np.cumsum(increments) - increments
    j = np.arange(N)%S
    phi = 2.*np.pi*j/S+prev
    def transfer(phi):
        phase = phi.reshape(d.K,S,1)*omega
        U = -np.sqrt(2./S)*np.stack([np.sin(phase),np.cos(phase)], -1)
        A = avg[0].reshape(d.K,2,2,4)
        return np.einsum('kjlp,klpa->klja', U, A).reshape(-1,4)
    linear = transfer(phi)
    wrong = transfer(phi+increments)
    slow_value = e.ravel() @ linear
    slow_cov = linear.T @ linear
    slow_z = np.linalg.solve(np.linalg.cholesky(slow_cov), slow_value)
    # Fixed complete clock, raw physical thermal derivative.
    fixed = full(z,t,d,increments,np.eye(2*N),thermal_only=True)[0]
    exact_cov = fixed[1].T @ fixed[1]
    exact = e.ravel() @ fixed[1]
    exact_z = np.linalg.solve(np.linalg.cholesky(exact_cov), exact)
    # Clock in a rounding cell, bridge standardized independently of the cell.
    real_clock = increments.sum()
    shifted = c + ((angle-real_clock)/(N*d.nu*np.sqrt(dt)) if d.nu else 0.)
    u = first(z[None], t[None], d, e, shifted, lam)[0][0]
    both = np.r_[e.ravel(), c.ravel()] @ jac[0]
    bridge_z = np.linalg.solve(L, both)
    observed = full(z,t,d,increments,np.zeros((1,2*N)),True,e[0])[0][0,0]
    y = observed.reshape(2,2)
    obs = (y[:,0]+1j*y[:,1])*np.exp(1j*omega*(real_clock-angle))
    input_value = np.linalg.solve(L,real(obs)-E[0])
    labels = bank(z[None], t[None], d, seed, special=True, rounding=320)
    return dict(slow_cov=distance(slow_cov,R[0]), slow_value=distance(slow_value,g[0]),
                wrong_post=distance(e.ravel()@wrong,g[0]), micro_cov=distance(exact_cov,C[0]),
                micro_value=distance(exact,p[0]-m[0]), micro_center=distance(fixed[0,0],m[0]),
                bridge=distance(both,u), slow_z=distance(slow_z,labels['z0'][0]),
                full_z=distance(exact_z,labels['z1'][0]), linear_z=distance(bridge_z,labels['z2'][0]),
                physical_x=distance(input_value,labels['y'][0]),
                snap_abs=abs(real_clock-angle), min_eig=np.linalg.eigvalsh(V[0])[0])


def check(k, case, seed):
    d = SPEC[k]
    N = d.K*S
    dt, _, _, _ = fields(d)
    z, t = [
        ([1.05+.2j,.9-.3j], [.55,-.7]),
        ([1.315+.12j,.05-1.315j], [.79,-.79]),
        ([3.15+.4j,.4+.3j], [.12,-.14]),
    ][case]
    z = np.array(z)
    t = np.array(t)
    e,c = draws(1,d,seed)
    increments = c.ravel() * d.nu * np.sqrt(dt)
    # Snap independently by minimizing raw angle distance.
    s = d.nu*np.sqrt(d.tau)
    mesh = np.linspace(-9.,9.,321)*s
    angle = mesh[np.argmin(abs(mesh-increments.sum()))]
    assert abs(snap(np.array([increments.sum()]),d)[0]-angle) < 1.e-12
    constant = np.full(N, angle/N)
    fn = lambda h: full(z,t,d,constant,h)[0]
    peak = full(z,t,d,constant,np.zeros((1,3*N)))[1]
    j = statistics(fn,3*N)
    E,V,B = base_state(z[None],t[None],d,np.array([angle]))
    V2,T = micro(z[None],t[None],d,np.array([angle]))
    physical_errors = moment_errors(j,(E[0],V[0],B[0],T[0]))
    avg = statistics(lambda h: averaged(z,t,d,h),4*d.K)
    e0,v0,t0,b0 = slow(z[None],t[None],d)
    slow_errors = moment_errors(avg,(e0[0],v0[0],b0[0],t0[0]))
    carrier = averaged(z,t,d,np.zeros((1,4*d.K)),angles=32)[0,0]
    checkctl = controls(z,t,d,seed,avg,j,angle,e,c,increments)
    row = dict(group=k,case=case,seed=seed,peak=peak,angle=angle,covariance_dual=distance(V2[0],V[0]),
               average32=distance(avg[1],carrier),**physical_errors,
               **{'avg_'+q:v for q,v in slow_errors.items()},**checkctl)
    return row


def main():
    rows = []
    for j,k in enumerate('IJKLMNO'):
        for case in range(3):
            result = check(k,case,BASE+100*j+case)
            rows.append(result)
            err = max(v for q,v in result.items() if q not in
                      ('group','case','seed','peak','angle','average32','wrong_post','snap_abs','min_eig'))
            print(k,case,'reference peak',round(result['peak'],4),
                  'max relative',format(err,'.3g'),'min eig',format(result['min_eig'],'.3g'),flush=True)
            assert err < 1.e-7 and result['min_eig'] > 0., result
    save('gateaudit_jets',rows)


if __name__ == '__main__':
    main()
