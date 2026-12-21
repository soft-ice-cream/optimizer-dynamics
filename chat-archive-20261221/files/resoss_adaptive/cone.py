"""Angle-integral layer constrained by the reflection bounds. NumPy CPU implementation."""
from common import np, record
import learn_integral as li
from scipy.special import expit


KMAX = .96 / np.sqrt((.28**2 + .28*.96 + .96**2)/3.)
CAP = .25*KMAX**2
LAWS = ("tangent", "positive", "cone")


def variables(coords):
    """Keep the same invariant inputs as learn_integral.features, with unnormalized complex axes."""
    h, W, B, D, wp, bp, dp, wi, bi, di, p = coords[:11]
    W2 = np.column_stack([W+wi, W+wp])
    BH = np.column_stack([B+bi, B+bp])
    info = np.column_stack([D+di, D+dp])
    prior = np.column_stack([1-p, p])
    x = KMAX*np.abs(W2)
    tau = np.divide(np.tanh(x), x, out=np.ones_like(x), where=x > 1.e-10)
    div = 8. + np.abs(W2)**2 + .5*info
    w = (.005 + .99*prior)/(CAP*div)
    assert (w > 0).all() and (w.sum(1) < 1).all()
    return li.features(coords)[1], h[:, None]*W2**2, -h[:, None]*BH, w, tau


def gates(logits, prior, tau, law):
    u, v = logits[:, :2], logits[:, 2:]
    if law == "tangent":
        r = prior
        w = r*(1.+u-(u*r).sum(1, keepdims=True))
    elif law in ("cone", "positive"):
        big = np.maximum(0., u.max(1, keepdims=True))
        z = np.exp(u-big)*prior
        reserve = (1.-prior.sum(1, keepdims=True))*np.exp(-big)
        w = r = z/(z.sum(1, keepdims=True)+reserve)
    else:
        raise ValueError(law)
    if law == "cone":
        q = expit(v)
        g = tau + (1.-tau)*q
        dg = (1.-tau)*q*(1.-q)
    else:
        g = tau + (1.-tau)*(.5+.25*v)
        dg = .25*(1.-tau)
    return w, r, g, dg


def response(z, logits, law, jac=False):
    _, a, c, prior, tau = z
    w, r, g, dg = gates(logits, prior, tau, law)
    q = CAP*(a*g+c)
    out = (q*w).sum(1)
    if not jac:
        return out
    du = r*(q-(r*q).sum(1, keepdims=True))
    dv = CAP*w*a*dg
    return out, np.column_stack([du, dv])


def start(z):
    return response(z, np.zeros((len(z[0]), 4)), "cone")


def predict(z, model):
    X = (z[0]-model["mx"])/model["sx"]
    v = li.sc.forward(X, model["w"])[0]
    return response(z, v, model["law"])


def restore(case, labels, law="cone"):
    """Load repeat 0. The returned score is complex, not a calibrated p-value."""
    from common import ROOT
    from orbit_test import SETTINGS
    config = {k:(e, l) for k, e, l, _ in SETTINGS}
    if case not in config or law not in ("free",)+LAWS:
        raise ValueError("Unknown configuration or output layer")
    eps, lam = config[case]
    key = law+"_"+str(labels)+"__"
    with np.load(ROOT/"cone"/f"models_{case}.npz", allow_pickle=False) as f:
        model = dict(mx=f[key+"mx"], sx=f[key+"sx"], w=[f[key+"w"+str(j)] for j in range(6)], law=law)

    def score(x):
        x = np.asarray(x)
        if x.ndim != 3 or x.shape[1:] != (12, 2) or not np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError("Expected a finite complex array [record, 12, 2]")
        c = li.coordinates(x, eps, lam)
        if law == "free":
            return li.forward_net(li.features(c), model)
        return predict(variables(c), model)

    return score


def loss_grad(z, y, weights, law):
    X = z[0]
    out, a, b = li.sc.forward(X, weights)
    m, dm = response(z, out, law, True)
    e = m-y
    grad = (dm*e.conj()[:, None]).real/len(y)
    j = (grad@weights[4].T)*(1.-b*b)
    k = (j@weights[2].T)*(1.-a*a)
    return .5*(np.abs(e)**2).mean(), [X.T@k, k.sum(0), a.T@j, j.sum(0), b.T@grad, grad.sum(0)]


def fit(z, y, seed, law="cone", steps=600, width=24, lr=.003, rows=480):
    mx = z[0].mean(0)
    sx = z[0].std(0)+1.e-6
    x = (z[0]-mx)/sx
    z = (x,)+z[1:]
    rng = np.random.default_rng(seed)
    w = li.sc.init(x.shape[1], width, 4, rng)
    w[4].fill(0.)
    w[5].fill(0.)
    m = [np.zeros_like(v) for v in w]
    v = [np.zeros_like(t) for t in w]
    for j in range(steps):
        ix = rng.integers(0, len(x), size=rows)
        _, grads = loss_grad(tuple(s[ix] for s in z), y[ix], w, law)
        step = lr*(.03+.485*(1.+np.cos(np.pi*j/steps)))
        for i, grad in enumerate(grads):
            m[i] = .9*m[i]+.1*grad
            v[i] = .999*v[i]+.001*grad*grad
            w[i] *= 1.-.01*step
            w[i] -= step*m[i]/(1.-.9**(j+1))/(np.sqrt(v[i]/(1.-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(a).all() for a in w)
    return dict(law=law, mx=mx, sx=sx, w=w)


def check():
    seed = 919000000
    rng = np.random.default_rng(seed)
    X = li.paths(288, seed+100, .06, 1., "raw")[:, 0]
    z = variables(li.coordinates(X, .06, 1.))
    h = np.exp(1j*rng.normal(size=(len(X), 1, 2)))
    transform = (h[:, 0, 1]*h[:, 0, 0].conj()**2)**2
    z2 = variables(li.coordinates(X*h, .06, 1.))
    y = li.score(X, .06, 1.)
    gr = []; rot = []; loss = []; jac = []
    zero = np.zeros((len(X), 4))
    init = response(z, zero, "cone", True)
    for law in LAWS:
        fit0 = fit(z, y, seed+200, law=law, steps=10)
        w = fit0["w"]
        w[4] += rng.normal(size=w[4].shape)*.15
        p = predict(z, fit0)
        rot.append(np.max(abs(predict(z2, fit0)-transform*p)))
        z0 = ((z[0]-fit0["mx"])/fit0["sx"],)+z[1:]
        error, gradients = loss_grad(z0, y, w, law)
        loss.append(abs(error-.5*(abs(p-y)**2).mean()))
        for _ in range(4):
            d = [rng.normal(size=t.shape) for t in w]
            def func(t):
                return loss_grad(z0, y, [u+t*v for u, v in zip(w, d)], law)[0]
            grad = sum((g*v).sum() for g, v in zip(gradients, d))
            gr.append(abs(grad-(func(1.e-6)-func(-1.e-6))/2.e-6))
        jac.extend([np.max(abs(a-b)) for a, b in zip(init, response(z, zero, law, True))])
    prior, tau = z[-2:]
    w, _, g, _ = gates(20.*rng.normal(size=zero.shape), prior, tau, "cone")
    assert np.min(w) >= 0 and np.max(w.sum(1)) <= 1.+1.e-12
    assert np.min(g-tau) >= -1.e-14 and np.max(g) <= 1.+1.e-14
    result = dict(gradient=max(gr), equivariance=max(rot), loss=max(loss), initial_jacobian=max(jac))
    print(result, flush=True)
    assert max(result.values()) < 1.e-8
    record("cone_check", result)


if __name__ == "__main__":
    check()
