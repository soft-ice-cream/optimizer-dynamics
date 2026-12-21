"""Independent nonlinear label and gradient audit. No fitted model or test sets.

Positive paired weights are used before averaging. A deterministic observation-
only predictor is held fixed to isolate gradient variance. All methods share
static conditions, process and sensor draws, and the endpoint selector.
"""
from common import np, time, sys, save, student
from period_core import draws
from period_bounded import simulate
import ends_feedback as original
from etaudit_period import bundle as finite
from ends_features import geometry
from ends_transport import AMP
from scipy.special import roots_hermitenorm, roots_legendre
from functools import lru_cache

SEED = 2960000000
CASES = (
    (3,12,.03), (3,12,.36), (3,12,1.), (3,12,8.64), (3,48,1.), (3,48,34.56),
    (1,12,.36), (1,12,1.), (1,12,8.64), (1,48,1.), (2,12,1.), (2,12,8.64),
    (1,2,.36), (2,2,.36), (3,2,.36))
METHODS = ('crn','average','exact','cov_only','period')


def crn(d, m, tau):
    p = simulate(d, m, AMP, tau)[0]
    n = simulate(d, m, -AMP, tau)[0]
    z = (p-n)/d[6][:, None, :]
    noise = d[9][..., 0]+1j*d[9][..., 1]
    g = .5*(z.conj()*noise).real.sum((1, 2))
    q = .25*(abs(z)**2).sum((1, 2))
    a = np.ones(len(q))
    return dict(p=p, a=n, w=.5*a, wneg=.5*a, M=a, Tp=np.tanh(g+q), Ta=np.tanh(g-q),
                hprior=a*0., info=np.zeros((len(p), 6)), shift=q)


@lru_cache(None)
def rule(n):
    x, w = roots_hermitenorm(n)
    y, v = roots_legendre(3*n)
    return x, w/np.sqrt(2.*np.pi), y*40., v*40.


def logcosh(y):
    return np.logaddexp(y, -y)-np.log(2.)


def conditional_second(h, e, n=80):
    """Integrate out sensor error of a binary Gaussian channel.

    The log-odds/2 is H=h+s*e+sqrt(e)*Z. The marginal H density equals
    N(h,e) times exp(-e/2)*cosh(H)/cosh(h). Integrating sech^2(H) only
    requires a one-dimensional quadrature independent of the original K.
    """
    x, w, y, v = rule(n)
    small = e < .4
    large = (~small) & (e < 80.)
    val = np.ones_like(h)
    a = h[small, None]+np.sqrt(e[small, None])*x
    val[small] -= np.exp(-.5*e[small]-logcosh(h[small]))*(np.exp(-logcosh(a))@w)
    a = .5*(h[large, None]-y)**2/e[large, None]+logcosh(y)
    val[large] -= (np.exp(-.5*e[large]-logcosh(h[large]))*(np.exp(-a)@v)
                   /np.sqrt(2.*np.pi*e[large]))
    return val


def observations(b, m, tau):
    K = b['p'].shape[1]
    norm = AMP*np.sqrt(K)*tau
    L = min(K-1, 7)
    y = np.concatenate([b['p'], b['a']])
    x = geometry(y, m, tau, L)['mixed']
    feat = np.tanh(x/3.)
    pred = np.tanh(norm*x)
    p, n = np.split(pred, 2)
    o, a = np.split(feat, 2)
    M, w, z = b['M'], b['w'], b.get('wneg', 1.-b['w'])
    h = b['hprior']+b['info'][:, 0]
    q = b['shift']
    T, U = b['Tp'], b['Ta']
    v = conditional_second(h, q)
    out = dict(
        second=np.mean(M*v)/norm**2,
        paired_second=np.mean(M*(w*T*T+z*U*U))/norm**2,
        residual=np.mean(M*(w*(T-p)**2+z*(U-n)**2))/norm**2,
        h0=np.mean(M*b['hprior']**2)/norm**2,
        process=np.mean(M*b['info'][:, 1])*AMP**2/norm**2,
        sensor=np.mean(M*q)/norm**2,
        cap=np.mean(b['info'][:, 5])/K,
        radius95=np.quantile(b['info'][:, 4], .95),
        mean=M.mean(), zero=int(np.sum((w==0.)|(z==0.))))
    for case, (t, u) in (('soft', (T, U)), ('hard', (1., -1.))):
        for pt, (j, k) in (('zero', (0.,0.)), ('init', (p,n))):
            bias = M*(w*(j-t)+z*(k-u))/norm
            grad = M*(w*(j-t)*o+z*(k-u)*a)/norm
            name = case+'_'+pt
            out[name+'_mean'] = grad.mean()
            out[name+'_bias_var'] = bias.var(ddof=1)
            out[name+'_slope_var'] = grad.var(ddof=1)
    return out


def make(d, m, tau, seed, method):
    rng = np.random.default_rng(seed)
    if method == 'crn':
        return crn(d, m, tau)
    if method in ('exact', 'average', 'end'):
        return original.bundle(d, m, tau, rng, kind=method, cap=1.)
    if method in ('period', 'cov_only', 'force_only'):
        return finite(d, m, tau, rng, cap=1., force=method!='cov_only',
                      observation=method!='force_only')
    raise ValueError(method)


def summarize(rows, methods):
    cases = {}
    for row in rows:
        cases.setdefault(row['i'], {}).setdefault(row['method'], []).append(row)
    out = []
    for i, v in cases.items():
        for method in methods:
            a = v[method]
            b = v['period']
            n = len(a)
            mult = student.ppf(.975, n-1)/np.sqrt(n)
            vals = {}
            for k in ('second','paired_second','residual','process','sensor','cap','radius95',
                      'soft_zero_bias_var','soft_zero_slope_var','soft_init_bias_var',
                      'soft_init_slope_var','hard_init_slope_var','hard_zero_slope_var','elapsed'):
                x = np.array([r[k] for r in a])
                y = np.array([r[k] for r in b])
                vals[k] = x.mean()
                if x.mean() > 0.:
                    ratio = y.mean()/x.mean()
                    se = mult*(y-ratio*x).std(ddof=1)/x.mean()
                    vals[k+'_period_ratio'] = ratio
                    vals[k+'_lower'] = ratio-se
                    vals[k+'_upper'] = ratio+se
                else:
                    for tag in ('_period_ratio','_lower','_upper'):
                        vals[k+tag] = ''
            for case in ('soft','hard'):
                for pt in ('zero','init'):
                    k = case+'_'+pt+'_mean'
                    x = np.array([r[k] for r in a])
                    y = np.array([r[k] for r in b])
                    vals[k] = x.mean()
                    vals[k+'_diff'] = np.mean(y-x)
                    vals[k+'_margin'] = mult*(y-x).std(ddof=1)
            out.append(dict(i=i, m=a[0]['m'], K=a[0]['K'], la=a[0]['la'], tau=a[0]['tau'],
                            n=n*a[0]['n'], batches=n, method=method, zero=sum(r['zero'] for r in a), **vals))
    return out


def run(N=16, count=512):
    rows = []
    start = time.perf_counter()
    for i, (m, K, la) in enumerate(CASES):
        tau = la/K
        for j in range(N):
            seed = SEED+10000*i+3*j
            d = draws(count, K, m, seed)
            for idx in np.random.default_rng(seed+2).permutation(len(METHODS)):
                method = METHODS[idx]
                if i == j == 0:
                    make(tuple(x[:1].copy() for x in d), m, tau, seed+1, method)
                clock = time.perf_counter()
                b = make(d, m, tau, seed+1, method)
                dt = time.perf_counter()-clock
                if j == 0:
                    h = b['hprior']+b['info'][:, 0]
                    q = b['shift']
                    err = np.max(abs(conditional_second(h, q)-conditional_second(h, q, 160)))
                    assert err < 2.e-5, (i, method, err)
                g = observations(b, m, tau)
                rows.append(dict(i=i, m=m, K=K, la=la, tau=tau, j=j, seed=seed, n=count,
                                 method=method, elapsed=dt, **g))
        print(i, m, K, la, round(time.perf_counter()-start, 2), flush=True)
        save('etaudit_nonlinear', rows)
        save('etaudit_nonlinear_summary', summarize(rows, METHODS))
    return rows


if __name__ == '__main__':
    run()
