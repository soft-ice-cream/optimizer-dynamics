"""Deterministic checks of the finite-step risk identity, not a vibration benchmark.

Only NumPy is used. Inputs and test moments are generated here. No other project
files are read or modified. Outputs are written beside this script.
"""
from pathlib import Path
import json
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

T, P, H = 4, 5, 4
ALPHA = np.array([0.38, 0.27, 0.21, 0.17])
THETA0 = np.array([.4, -.2, .15, .1, -.15])
NODES = 15
J = np.diag([1., -1.])
Q, W = hermegauss(NODES)
W /= W.sum()


def cm(z):
    a, b = z
    return np.array([[a, -b], [b, a]])


def pair(z):
    return np.stack([z.real, z.imag], axis=-1).reshape(*z.shape[:-1], -1)


def difference(array):
    u, v = array.T
    return np.column_stack((u, v, v-u))


def system(t):
    """Four lags share one innovation. There are four training starts and a test start."""
    rng = np.random.default_rng(4001+t)
    maps = rng.normal(scale=.36, size=(H, 2, 2, P))
    phase = difference(rng.uniform(-2., 2., (H, 2)))
    a = difference(rng.uniform(-1.3, 1.3, (H, 2)))
    b = difference(rng.uniform(-1., 1., (H, 2)))
    b[0] = 0.
    return maps, phase, a, b


def moments(t, eps):
    maps, phase, a, b = system(t)
    v = np.sqrt(eps)*a
    w = v + eps**1.5*b
    direction = np.exp(1j*phase)
    low = direction*np.exp(1j*Q[:, None, None]*v)
    truth = direction*np.exp(1j*Q[:, None, None]*w)
    base = pair(truth-low+direction*np.exp(-v*v/2))
    mu = pair(direction*np.exp(-w*w/2))
    cov = pair(1j*direction*(w*np.exp(-w*w/2)-v*np.exp(-v*v/2)))
    C = pair(1j*direction*b)
    D = (cov/eps**1.5-C)/eps
    return maps, base, mu, cov, C, D


def quadratic(maps, bank):
    # Half squared loss = 1/2 + theta^T D theta/2 - b^T theta.
    mat = np.zeros((len(bank), P, P))
    rhs = np.zeros((len(bank), P))
    for row, m in enumerate(bank):
        for (d, g), x in zip(maps, m):
            a = cm(x[:2])
            mat[row] += d.T@d + g.T@g + d.T@a@g + g.T@a.T@d
            rhs[row] += d.T@x[2:4] + g.T@x[4:6]
    return mat/H, rhs/H


def grad_jacobian(maps, theta):
    block = []
    for d, g in maps:
        a = d.T@cm(g@theta) + g.T@cm(d@theta)@J
        block.append(np.concatenate([a, -d.T, -g.T], axis=1))
    return np.concatenate(block, axis=1)/H


def update(theta, mass, steps, mat, rhs):
    assert len(mass) == len(theta)
    s = np.eye(P) - steps*mat
    out = theta[None, :, :]@s.transpose(0, 2, 1) + steps*rhs[:, None, :]
    return out.reshape(-1, P), (W[:, None]*mass).ravel()


def quadratic_mean(vectors, mat, mass, second=None):
    if second is None:
        second = vectors
    return float(np.dot(mass, ((vectors@mat)*second).sum(axis=-1)))


def trial(eps):
    test_maps, _, test_mu, *_ = moments(T, eps)
    test_mat, test_rhs = quadratic(test_maps, test_mu[None])
    test_mat, test_rhs = test_mat[0], test_rhs[0]

    def test_risk(theta, mass):
        return .5 + .5*quadratic_mean(theta, test_mat, mass) - float(mass@(theta@test_rhs))

    # Compare two independent constructions: forward enumeration and the
    # baseline backward Hessian recursion. Covariances use analytic moments.
    suffix = [None]*T + [test_mat]
    records = []
    mean_error = cov_error = jac_error = 0.
    for t in range(T):
        maps, base, mu, cov, C, D = moments(t, eps)
        mean_error = max(mean_error, np.abs(np.einsum('q,qhi->hi', W, base)-mu).max())
        cov_error = max(cov_error, np.abs(np.einsum('q,qhi->hi', W*Q, base)-cov).max())
        models = {}
        for sign in [0, 1, -1]:
            bank = base-sign*eps**1.5*Q[:, None, None]*C
            models[sign] = quadratic(maps, bank)
        models['exact'] = quadratic(maps, base-Q[:, None, None]*cov)
        cmat, crhs = quadratic(maps, C[None])
        dmat, drhs = quadratic(maps, D[None])
        zero, _ = quadratic(maps, np.zeros_like(C[None]))
        cmat, dmat = cmat[0]-zero[0], dmat[0]-zero[0]
        crhs, drhs = crhs[0], drhs[0]
        direct = grad_jacobian(maps, THETA0)@C.ravel()
        jac_error = max(jac_error, np.max(np.abs(cmat@THETA0-crhs-direct)))
        records.append((models, cmat, crhs, dmat, drhs))
    for t in range(T-1, -1, -1):
        m = np.eye(P)-ALPHA[t]*records[t][0][0][0]
        suffix[t] = np.einsum('q,qij,jk,qkl->il', W, m.transpose(0, 2, 1), suffix[t+1], m)

    scores = {}
    for sign in [0, 1, -1, 'exact']:
        theta = THETA0[None].copy()
        mass = np.ones(1)
        S = K = cross = 0.
        for t, (models, cmat, crhs, dmat, drhs) in enumerate(records):
            a = theta@cmat.T-crhs
            b = theta@dmat.T-drhs
            S += ALPHA[t]**2*quadratic_mean(a, suffix[t+1], mass)
            K += ALPHA[t]**2*quadratic_mean(b, suffix[t+1], mass)
            cross += ALPHA[t]**2*quadratic_mean(a, suffix[t+1], mass, b)
            theta, mass = update(theta, mass, ALPHA[t], *models[sign])
        assert abs(mass.sum()-1) < 1.e-12
        score = test_risk(theta, mass)
        if sign == 0:
            baseline = score
        if sign == 'exact':
            formula = .5*eps**3*(S+2*eps*cross+eps**2*K)
            bound = .5*eps**3*(np.sqrt(S)-eps*np.sqrt(K))**2
        else:
            formula = .5*eps**3*((2*sign-sign**2)*S+2*eps*sign*cross)
            bound = .5*eps**3*((2*sign-sign**2)*S-2*eps*abs(sign)*np.sqrt(S*K))
        scores[sign] = dict(score=score, gain=baseline-score, identity=formula,
                            bound=bound, S=S, K=K, cross=cross)
        assert abs(score+formula-baseline) < 5.e-13
        assert bound <= formula+1.e-15
    assert max(mean_error, cov_error, jac_error) < 1.e-12
    return dict(epsilon=eps, mean_error=mean_error, cov_error=cov_error,
                jac_error=jac_error, base=scores[0]['score'], correct=scores[1],
                reversed=scores[-1], projection=scores['exact'])


def cache_counterexample():
    # With a single cached sample and the *same* random denominator, even the
    # exact mean gradients need not give the lower population test risk.
    q = np.array([-1., 1.])
    x = np.exp(1j*np.arccos(.5*q))
    beta = .5
    y = (1.+x)/abs(1.+x)*np.exp(1j*np.arccos(np.sqrt(2.)*beta/abs(1.+x)))
    m = pair(np.column_stack([x, y, y*x.conj()]))
    corrected = m.copy()
    corrected[:, 0] -= .5*q
    curves = []
    for labels in (m, corrected):
        h = 1.+labels[:, 0]
        b = (labels[:, 2]+labels[:, 4])/np.sqrt(2.)
        assert np.allclose(b, beta)
        theta = b/(h+1.)
        pred = theta[:, None]*(1.+x[None])/np.sqrt(2.)
        score = .5*np.mean(abs(pred-y[None])**2)
        curves.append(float(score-.5*(1.-beta**2)))
    assert np.allclose(curves, [53/1800, 1/32], rtol=0., atol=5.e-15)
    return dict(base_excess=curves[0], corrected_excess=curves[1])


if __name__ == '__main__':
    data = [trial(v) for v in (.4, .3, .25, .23, .2, .1, .05, .025, .0125, .00625, .003125)]
    for d in data:
        print(d['epsilon'], *(format(d['correct'][k], '.9g') for k in ('gain', 'identity', 'bound')),
              format(d['reversed']['gain'], '.9g'), format(d['projection']['gain'], '.9g'))
    assert all(d['correct']['gain'] > 0 and d['reversed']['gain'] < 0 for d in data[-3:])
    assert data[0]['correct']['gain'] < 0.
    assert all(d['projection']['gain'] > 0 for d in data)
    ratio = data[-2]['correct']['identity']/data[-1]['correct']['identity']
    print('last order', float(np.log2(ratio)))
    counter = cache_counterexample()
    print('cached ridge', counter)
    info = dict(steps=T, dimension=P, lags=H, nodes=NODES, learning_rates=ALPHA.tolist(),
                data=data, last_order=float(np.log2(ratio)), cached_ridge=counter)
    Path(__file__).with_name('checks.json').write_text(
        json.dumps(info, indent=2, allow_nan=False)+'\n', encoding='utf8')
