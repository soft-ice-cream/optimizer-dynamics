"""Offline comparison to frozen 288-model outputs and prefix invariance checks."""
import numpy as np
from baseline import ROOT, N, H, KEYS, predict


def main():
    with np.load(ROOT/'legacy_case.npz') as f:
        a, pre, pos = f['a'], f['pre'], f['pos']
        z = predict(a, pre, pos)
        for key in KEYS:
            diff = np.max(np.abs(z[key]-f[key]))
            print(f'{key} max absolute difference {diff:.3g}')
            np.testing.assert_allclose(z[key], f[key], atol=1e-10, rtol=1e-10)
    assert all(d.dtype == np.float64 and d.shape == (12, 96) for d in z.values())
    for step in (0, 1, 35, 95):
        mutated = a.copy()
        mutated[:, N+step:] = -2.*mutated[:, N+step:] + 1.25
        v = predict(mutated, pre, pos)
        for key in KEYS:
            n = H if key == 'history' else step
            np.testing.assert_allclose(v[key][:, :n], z[key][:, :n], rtol=0, atol=1e-13)
    np.testing.assert_allclose(z['point'], np.clip(z['bank'], np.minimum(z['history'], 2*z['mid']-z['history']),
                                                  np.maximum(z['history'], 2*z['mid']-z['history'])), atol=1e-12)
    print('PASS fixed legacy sample, history-only baseline, causal truncation, point and midpoint consistency')


if __name__ == '__main__':
    main()
