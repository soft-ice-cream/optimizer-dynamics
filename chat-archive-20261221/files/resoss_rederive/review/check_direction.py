"""Check the anti correction for h=4. Deterministic one-cell Gaussian cubature.

Run from the workspace: python -B resoss_rederive/review/check_direction.py
Only direction_check.json in this folder is written. No dataset or training run is used.
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bridge as br
import numpy as np

L = 32


def cubature():
    # +/- sqrt(3) on one or two axes. The omitted origin contributes zero
    # to both integrands since chi=0 and the two proxy endpoints agree.
    d = 4*L
    i, j = np.triu_indices(d, 1)
    ii = np.arange(len(i))
    half = np.zeros((d+2*len(i), d))
    half[:d] = np.eye(d)
    half[d+ii, i] = half[d+ii, j] = 1.
    half[d+len(i)+ii, i] = 1.
    half[d+len(i)+ii, j] = -1.
    half *= np.sqrt(3.)
    w = np.full(len(half), 1./36.)
    w[:d] = (4.-d)/18.
    assert np.allclose(2.*np.einsum('n,ni,nj->ij', w, half, half, optimize=True),
                       np.eye(d), atol=1e-12)
    assert np.allclose(2.*np.einsum('n,ni,nj->ij', w, half**2, half**2, optimize=True),
                       np.ones((d, d))+2.*np.eye(d), atol=1e-12)
    return np.vstack([half, -half]).reshape(-1, L, 4), w


class Replay:
    def __init__(self, u):
        self.rows = iter(u.transpose(1, 0, 2))

    def standard_normal(self, shape):
        row = next(self.rows)
        assert row.shape == shape
        return row.copy()


def real(v):
    # Re X, Re Y, Re C, Im X, Im Y, Im C
    return np.column_stack([v.real, v.imag])


def nf(z, p):
    return real(br.jets(z, p, br.N(z, p), 0.*z, 0.*z)[1])


def setup(shared, n):
    p = dict(shared=shared, kappa=.8, clock=.9, delta=.4,
             gamma=[.12, .18], force=[.42, .55], sigma=[.10, .12])
    z = np.array([1.+0j, np.exp(1j*np.pi/4)])
    p = {k: np.repeat(np.asarray(v)[None, ...], n, axis=0) for k, v in p.items()}
    return br.expose(p, np.repeat(z[None, :], n, axis=0))


def one_cell(p, u, w, delta, M):
    eps = delta**2
    z = br.init(p)
    with patch.object(np.random, 'default_rng', return_value=Replay(u)):
        Z = br.gen.simulate(p, 0, eps=eps, frames=2)[:, 1]
    noise, rot, chi = br.cell(p, Replay(u), eps)
    angles = np.exp(1j*p['delta'][:, None]*np.array([0., eps]))
    m = br.skeleton(p, z, eps, 'step')/angles
    S = (m+noise)*rot
    other = (m-noise)*angles**2*rot.conj()
    R = real(br.F(Z, p['sigma'])-br.F(S, p['sigma']))
    g = .5*(nf(S, p)-nf(other, p))
    # Odd and even parts w.r.t. actual raw innovations, not the whitened proxy.
    R1, R2 = np.split(R, 2)
    g1, g2 = np.split(g, 2)
    D = (((R1-R2)*w[:, None]).T @ chi[:len(w)])/delta**3
    ev = (.5*((R1+R2)*w[:, None]).T @ (g1+g2))/delta**4
    C = D@M.T + ev
    direct = (R*np.tile(w, 2)[:, None]).T @ g/delta**4
    return np.stack([C, direct, ev])


def check(shared, u, w):
    p = setup(shared, len(u))
    p6 = setup(shared, 6)
    M = real(br.coefficient(p6, br.init(p6), np.eye(6))).T
    p4 = setup(shared, 4)
    z = br.init(p4)
    v = np.vstack([np.eye(2), 1j*np.eye(2)])
    G = real(br.jets(z, p4, v, br.N(z, p4), br.DN(z, p4, v))[-1]).T
    grid = [.04, .02, .01, .005]
    raw = np.stack([one_cell(p, u, w, delta, M) for delta in grid])
    ext = (4*raw[1:]-raw[:-1])/3
    C, direct, even = ext[-1]
    H = 14*(M@M.T)+6*(C+C.T)
    eig, dirs = np.linalg.eigh(H)
    direction = dirs[:, 0]
    paired = .5*np.linalg.norm(M.T@direction)**2
    result = dict(
        shared=shared, delta_grid=grid, C_norm=np.linalg.norm(C),
        extrapolation_change=np.linalg.norm(ext[-1, 0]-ext[-2, 0]),
        direct_gap=np.linalg.norm(C-direct), even_norm=np.linalg.norm(even),
        G_singular_values=np.linalg.svd(G, compute_uv=False).tolist(),
        GC_singular_values=np.linalg.svd(np.column_stack([G, C]), compute_uv=False).tolist(),
        H_eigenvalues=eig.tolist(), worst_unit_direction=direction.tolist(),
        paired_gain_same_direction=paired,
    )
    assert eig[0] < 0 < eig[-1] and paired > 0
    assert max(result['direct_gap'], result['extrapolation_change'])*24 < -eig[0]
    return result


def limiting_check():
    # Exact phase differentiation at vanishing damping in normalized coordinates.
    t = np.arange(L+1)/L
    w = np.full(L+1, 1./L)
    w[[0, -1]] *= .5
    th = 2*np.pi*t
    c = 1/(2*L*np.tan(4*np.pi/L))
    # d=lambda=1. At a=b=1, vary only the first clock.
    da = np.sum(w*t*(-4j)*np.cos(2*th)*np.exp(-1j*th)*(np.sin(th)+1j*np.cos(th)))
    db = np.sum(w*t*(-2j)*np.sin(2*th)*np.exp(-2j*th))
    assert np.allclose([da.real, db.real, db.imag], [1., -.5, c])
    Df = db.real+(2/c)*db.imag
    assert np.isclose(14-12*Df, -4.)
    # At a=1,b=exp(i*pi/4), vary the common clock.
    b = np.exp(1j*np.pi/4)
    da = np.sum(w*t*1j*(2j*b*np.exp(2j*th)-2j*b.conjugate()*np.exp(-2j*th)
                         -4j*b.conjugate()*np.exp(-4j*th)))
    db = np.sum(w*t*.5j*(-4j*np.exp(-2j*th)-4j*np.exp(-4j*th)))
    p = lambda k: k/(2*L*np.tan(k*np.pi/L))
    common = (db+2*b*da.conjugate()).real
    assert np.isclose(common, 2*(p(2)+p(4)))
    return dict(c=c, anti_gain_scaled=14-12*Df, paired_gain_scaled=.5,
                common_clock_ReC=common)


if __name__ == '__main__':
    u, w = cubature()
    result = dict(limit=limiting_check(), finite=[check(s, u, w) for s in [False, True]])
    output = json.dumps(result, indent=2, allow_nan=False)
    (HERE/'direction_check.json').write_text(output+'\n', encoding='utf8')
    print(output)
