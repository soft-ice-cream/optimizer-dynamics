"""Offline oracle comparison, common-anchor check and prefix invariance."""
from baseline import (ROOT, N, H, KEYS, LEGACY, predict, ridge, geometry, prefix,
                      update, ALPHA, project, np)
from scipy.special import logsumexp, softmax


def check_direct(a, pre, pos, z):
    """Independent NumPy intersection over all surviving per-model intervals."""
    common = ridge(a, pre, pos)
    for v in np.unique(pos):
        ix = np.flatnonzero(pos == v)
        plans = geometry(v)
        initial, _ = prefix(a[ix], pre[ix], v, *plans[0])
        r = [update(a[ix], initial, post, *g) for post, g in zip((v, -v), plans)]
        mu, logw = [np.concatenate(items, axis=1) for items in zip(*r)]
        level = logsumexp(logw, axis=1, keepdims=True)+np.log(ALPHA/logw.shape[1])
        live = np.logical_and.accumulate(logw>level, axis=2)[:, :, 1:]
        mean = (softmax(logw[:, :, 1:], axis=1)*mu).sum(axis=1)
        np.testing.assert_allclose(mean,z['bank'][ix],atol=1.e-11,rtol=1.e-11)
        for label, centre in (('',z['history']), ('common_',common)):
            b = centre[ix]
            ends = 2*mu-b[:,None,:]
            left = np.max(np.where(live,np.minimum(b[:,None,:],ends),-np.inf),axis=1)
            right = np.min(np.where(live,np.maximum(b[:,None,:],ends),np.inf),axis=1)
            left = np.where(live.any(axis=1),left,b)
            right = np.where(live.any(axis=1),right,b)
            for key, expected in [('point',np.clip(mean,left,right)), ('mid',(left+right)/2)]:
                np.testing.assert_allclose(z[label+key][ix],expected,atol=1e-11,rtol=1e-11)
    assert np.max(np.abs(common-z['history']))>1.e-3
    assert np.max(np.abs(z['common_point']-z['point']))>1.e-3


def check_empty():
    # Opposite eliminations at prefix and first step leave no active hypothesis.
    logs = np.zeros((1,H+1,2))
    logs[0,0,0],logs[0,1,1] = -100.,-100.
    mu = np.ones((1,H,2))
    b = np.full((1,H),.23)
    vals = project(mu,logs,b,-b)
    for out,original in zip(vals[1:],(b,b,-b,-b)):
        np.testing.assert_allclose(out,original,atol=0,rtol=0)


def main():
    with np.load(ROOT/'legacy_case.npz') as f:
        a, pre, pos = f['a'], f['pre'], f['pos']
        z = predict(a, pre, pos)
        for key in LEGACY:
            diff = np.max(np.abs(z[key]-f[key]))
            print(f'{key} max absolute difference {diff:.3g}')
            np.testing.assert_allclose(z[key], f[key], atol=1e-10, rtol=1e-10)
    assert all(d.dtype == np.float64 and d.shape == (12, 96) for d in z.values())
    check_direct(a,pre,pos,z)
    check_empty()
    for step in (0, 1, 35, 95):
        mutated = a.copy()
        mutated[:, N+step:] = -2.*mutated[:, N+step:] + 1.25
        v = predict(mutated, pre, pos)
        for key in KEYS:
            n = H if key == 'history' else step
            np.testing.assert_allclose(v[key][:, :n], z[key][:, :n], rtol=0, atol=1e-13)
    np.testing.assert_allclose(z['point'], np.clip(z['bank'], np.minimum(z['history'], 2*z['mid']-z['history']),
                                                  np.maximum(z['history'], 2*z['mid']-z['history'])), atol=1e-12)
    print('PASS frozen sample, causal prefix, direct intersection at both centres, empty-set fallback')


if __name__ == '__main__':
    main()
