"""Coupled strong short-time check for the continuous averaged system, no network.

CPU, NumPy only. All outputs go next to this script. The additive SDE is
integrated by Heun without using the expansion under test. Paired coarsening
and the exact conditional Gaussian Brownian area distinguish time-step error.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import argparse
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
N = 12288
BATCH = 256
STEPS = 128
SEED = 8725003
H = np.array([.04, .02, .01, .005, .0025, .00125])
CASES = [('common', 1., .8), ('independent', 0., .8),
         ('independent_half_pi', 0., np.pi/2)]
DATA = dict(I1=1.3, I2=.8, kappa=.72, clock=1., angle1=.29, delta=.25,
            gamma1=.13, gamma2=.10, temp1=.32, temp2=.32)
G1, G2 = DATA['gamma1'], DATA['gamma2']
L1, L2 = -G1, -G2+1j*DATA['delta']
S1, S2 = np.sqrt(G1*DATA['temp1']), np.sqrt(G2*DATA['temp2'])
A = np.sqrt(DATA['I1'])*np.exp(1j*DATA['angle1'])
B = np.sqrt(DATA['I2'])*np.exp(1j*(2*DATA['angle1']+np.array([q[2] for q in CASES])))
V = 8.*DATA['clock']**2*(1.-np.array([q[1] for q in CASES]))
C = 1j*DATA['kappa']/(2*np.sqrt(2))

def coefficients():
    x, y = DATA['I1'], DATA['I2']
    k, s = DATA['kappa'], DATA['clock']
    v1 = 2*k**2*x*y*S1**2/3
    v2 = .5*k**2*x**2*S2**2
    return np.array([[v1, 4*k**2*s**2*(1-r)*x*x*y*np.cos(p)**2/3, v2]
                     for _, r, p in CASES])

def bound(T):
    # Explicit upper bound on the L2 remainder coefficient in the note.
    a, b, c = abs(A), abs(B), abs(C)
    d, r = 2*S1*S1+4*S2*S2, max(S1*S1, 2*S2*S2)
    M = np.sqrt(a*a+2*b*b+(d+14*r)*T)
    q = abs(L1)*M+2*c*M*M
    b8 = 384**(1/8)*S1+q*np.sqrt(T)
    b4 = 8**.25*S1+q*np.sqrt(T)
    Q = b4**2 + 2*a*q + 2*a*S1*np.sqrt(2*V)+np.sqrt(3)*a*a*V/2
    d2 = .5*c*(Q+abs(L2)*M*M)
    d4 = c*(abs(L2)*M*M*np.sqrt(T)/2+
            (2/3)*((M+a)*b8+3**.25*a*a*np.sqrt(V)))
    l4 = abs(L2)*(b+8**.25*S2*np.sqrt(T))
    return 2*b*d2+2*8**.25*S2*d4+2*l4*c*M*M+c*c*M**4

def increments(rng):
    dw = rng.standard_normal((STEPS, BATCH, 5))/np.sqrt(STEPS)
    t = 1.-(np.arange(STEPS)+.5)/STEPS
    jt = (dw*t[:, None, None]).sum(axis=0)
    j = jt + rng.standard_normal((BATCH, 5))/(STEPS*np.sqrt(12.))
    return dw, j

def fit_grid(dw, j, h, k=C):
    steps, batch = dw.shape[:2]
    d = h/steps
    dt = d[None, None, :]
    sh = np.sqrt(h)[None, None, :]
    b = B[None, :, None]
    sd = np.sqrt(V)[None, :, None]
    x = np.full((batch, len(B), len(h)), A, complex)
    y = np.broadcast_to(b, x.shape).copy()
    ell = y.copy()
    theta = np.zeros_like(x.real)
    # Heun for the entire coupled system, same paths for the uncoupled oscillator.
    for z in dw:
        w1 = (z[:, 0]+1j*z[:, 1])[:, None, None]*S1*sh
        w2 = (z[:, 2]+1j*z[:, 3])[:, None, None]*S2*sh
        dtheta = z[:, 4, None, None]*sd*sh
        r = np.exp(1j*theta)
        f1 = L1*x+2*k*x.conj()*y*r.conj()
        f2 = L2*y+k*x*x*r
        xt = x+dt*f1+w1
        yt = y+dt*f2+w2
        theta += dtheta
        r = np.exp(1j*theta)
        x += dt*.5*(f1+L1*xt+2*k*xt.conj()*yt*r.conj())+w1
        y += dt*.5*(f2+L2*yt+k*xt*xt*r)+w2
        ell += .5*dt*L2*(2*ell+dt*L2*ell+w2)+w2
    assert np.isfinite(y).all()
    if k == 0:
        assert np.max(abs(y-ell)) < 1.e-12
    # Exact expectation under the discretised linear recurrence.
    m2 = abs(1+L2*d+.5*(L2*d)**2)**2
    mu_l = abs(b)**2*m2**steps + 2*S2**2*abs(1+.5*d*L2)**2*d*sum(m2**i for i in range(steps))
    target = abs(y)**2
    linear = target-(abs(ell)**2-mu_l)
    def corrections(area):
        j1 = (area[:, 0]+1j*area[:, 1])[:, None, None]
        jb = area[:, 4, None, None]*sd
        end = dw.sum(0)
        w2 = (end[:, 2]+1j*end[:, 3])[:, None, None]
        qt = 2*((b.conj()*(2*k*A*S1*j1+1j*k*A*A*jb))).real
        q2 = 2*((k*A*A).conjugate()*S2*w2).real
        return (qt+q2)*h**1.5, q2*h**1.5
    jt = (dw*(1.-(np.arange(steps)+.5)/steps)[:, None, None]).sum(0)
    q, q2 = corrections(j)
    qt, _ = corrections(jt)
    return np.stack([target, linear, linear-q2, linear-q, linear+q, linear-qt, q], axis=-1)

def compute():
    rng = np.random.default_rng(SEED)
    chunks = [[], []]
    for i in range(N//BATCH):
        dw, j = increments(rng)
        if i == 0:
            fit_grid(dw[:, :3], j[:3], H[:1], k=0)
        coarse = dw.reshape(STEPS//2, 2, BATCH, 5).sum(1)
        for bucket, seq in zip(chunks, [coarse, dw]):
            bucket.append(fit_grid(seq, j, H))
    return [np.concatenate(rows) for rows in chunks]

def summaries(data):
    assert data.shape == (N, len(B), len(H), 7)
    vv = np.var(data, axis=0, ddof=1)
    err2 = (data-data.mean(axis=0))**2 * (N/(N-1))
    se_gain = (err2[..., 1]-err2[..., 3]).std(axis=0, ddof=1)/np.sqrt(N)
    mean_check = data[..., 6].mean(0)/np.sqrt(vv[..., 6]/N)
    result = {}
    for i, (name, rho, psi) in enumerate(CASES):
        v = vv[i]
        rows = [dict(h=float(h), plain=float(r[0]), linear=float(r[1]),
                     deterministic_leading=float(r[2]), tangent=float(r[3]),
                     wrong_sign=float(r[4]), tangent_grid=float(r[5]), q=float(r[6]),
                     linear_over_h3=float(r[1]/h**3), tangent_over_h4=float(r[3]/h**4),
                     q_over_h3=float(r[6]/h**3), tangent_over_linear=float(r[3]/r[1]),
                     gain=float(r[1]-r[3]), paired_gain_se=float(se_gain[i, j]),
                     q_mean_z=float(mean_check[i, j])) for j,(h, r) in enumerate(zip(H, v))]
        slopes = {key:float(np.polyfit(np.log(H[-4:]),np.log(v[-4:, col]),1)[0])
                  for key,col in [('linear',1),('tangent',3),('tangent_grid',5)]}
        result[name] = dict(rho=rho, psi=psi, rows=rows, last_four_log_slopes=slopes)
    return result

def main():
    coeff = coefficients()
    T = .01
    K = bound(T)
    scopes = {}
    for name, values, k in zip([q[0] for q in CASES], coeff, K):
        edge = min(T, values.sum()/(4*k*k))
        scopes[name] = dict(V1=float(values[0]), VB=float(values[1]), V2=float(values[2]),
                            V=float(values.sum()), T=T, K=float(k), h_bound=float(edge))
    coarse, fine = compute()
    coarse_result, fine_result = summaries(coarse), summaries(fine)
    print('N', N, 'fine steps', STEPS)
    for name in scopes:
        r = fine_result[name]
        print(name, scopes[name],r['last_four_log_slopes'])
        print('    h   linear/h^3   tangent/h^4   q/h^3    tangent/linear    coarse/fine')
        for x, y in zip(r['rows'], coarse_result[name]['rows']):
            print('  %.5f  %.7f    %.7f   %.7f    %.5f    %.5f' %
                  (x['h'], x['linear_over_h3'], x['tangent_over_h4'], x['q_over_h3'],
                   x['tangent_over_linear'], y['tangent']/x['tangent']))
    output = dict(parameters=DATA, paths=N, seed=SEED, fine_steps=STEPS, coarse_steps=STEPS//2,
                  bounds=scopes, fine=fine_result, coarse=coarse_result)
    (OUT/('energy_check.json' if STEPS==128 else 'energy_refined.json')).write_text(
        json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--refine',action='store_true',help='Run independent finer-grid validation')
    if p.parse_args().refine:
        STEPS = 1024
        SEED = 8725037
        H = np.append(H,[.000625,.0003125,.00015625])
    main()
