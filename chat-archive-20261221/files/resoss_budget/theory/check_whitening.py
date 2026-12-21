"""One period only. Checks analytic coefficients and coupled high/low paths on CPU."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import levels as sim
import numpy as np

N = 8192
SEED = 6127953


def exact(k):
    """Direct contraction over 32 independent clock directions, then closed forms."""
    n = sim.S
    angle = 2*np.pi*k/n
    r = -1j * np.sqrt(2/n) * np.exp(-1j*angle*np.arange(n))
    base = np.stack((r.real, r.imag))
    cf = np.zeros((2, 2))
    cw = np.zeros((2, 2))
    for i in range(n):
        delta = -1j*r*(np.arange(n) > i)/np.sqrt(n)
        f = np.stack((delta.real, delta.imag))
        h = f@base.T
        w = (.5*(h+h.T))@base
        cf += f@f.T
        cw += w@w.T
    expected_f = (n-1 + np.array([-1., 1.])/np.sin(angle))/(2*n)
    expected_w = np.eye(2)/(2*n*n*np.sin(angle)**2)
    err = max(abs(np.linalg.eigvalsh(cf)-expected_f).max(), abs(cw-expected_w).max())
    assert err < 1.e-13
    return dict(k=k, fourier=cf.tolist(), white=cw.tolist(),
                trace_ratio=float(np.trace(cw)/np.trace(cf)),
                psd_factor=float(np.linalg.eigvalsh(cw).max()/np.linalg.eigvalsh(cf).min()),
                contraction_error=float(err))


def paired(eps):
    p = sim.setup(N, SEED)
    z, rec = sim.high(p, SEED+1, eps, frames=1, retain=True)
    scale = eps * np.sqrt(p['gamma']*p['force']) * p['clock'][:, None]*sim.K
    out = {}
    traces = []
    for style in ('fourier', 'white'):
        w, rot = sim.couple(p, rec, eps, style)
        low = sim.low_path(p, w, rot, eps, 'avg')
        err = (z[:, 1]-low[:, 1])/scale
        vals = np.stack((err.real, err.imag), axis=2)
        gram = np.einsum('nki,nkj->kij', vals, vals)/N
        out[style] = gram.tolist()
        traces.append(abs(err)**2)
    a, b = traces
    ratio = b.mean(axis=0)/a.mean(axis=0)
    se = (b-ratio*a).std(axis=0, ddof=1)/np.sqrt(N)/a.mean(axis=0)
    return dict(eps=eps, uncentered_matrices=out, trace_ratio=ratio.tolist(),
                approx_se=se.tolist())


if __name__ == '__main__':
    data = dict(seed=SEED, n=N, substeps=sim.S, periods=1,
                theory=[exact(k) for k in (1, 2)],
                paired=[paired(eps) for eps in (.06, .001, .00001, .000001)])
    (HERE/'whitening.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')
    for row in data['theory']:
        print(row['k'], row['trace_ratio'], row['psd_factor'], row['contraction_error'])
    for row in data['paired']:
        print(row['eps'], row['trace_ratio'], row['approx_se'])
