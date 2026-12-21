"""Small CPU-only regression on synthetic probes, no training or test files."""
import json
import sys
import numpy as np
from data import N, OUT
from track import INIT, METHODS, filter_all, initialize
from particle import pf

F = np.array([[1., 0., 1.], [0., 1., 2.], [0., 0., 1.]])
P0 = np.diag([.10, .18, .0001])
relative = np.array([2., -1., 0.])
uk = np.vstack([np.zeros(3), 2*np.eye(3), -2*np.eye(3)])
wu = np.array([.25] + [.125]*6)
# Full integration in the two phase coordinates; the last independent
# Cholesky coordinate has zero cross moment with the measurement.
t, wt = np.polynomial.hermite_e.hermegauss(32)
gh = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
wg = np.outer(wt, wt).ravel()/(2*np.pi)


def drive(sig, rho):
    s = 2*np.pi*sig
    return np.array([[s/2, s/np.sqrt(12), .04, 0],
                     [s, s/np.sqrt(3), .08*rho, .08*np.sqrt(1-rho*rho)],
                     [s, 0, 0, 0]])


def reference(x, h, start, band, kind, sig, rho):
    L = drive(sig, rho)
    m, P, ll, f, floor = start, P0, 0., 0., 1.
    for j in range(INIT, N+h):
        m, P = F@m, F@P@F.T + L@L.T
        visible = np.array([j < N or band == 2, j < N or band == 1])
        if kind == 0:
            z = np.cos(m[:2]) @ visible
            H = np.r_[-np.sin(m[:2])*visible, 0.]
            c = P@H
            S = 1 + H@c
        else:
            pts, w = (uk, wu) if kind == 1 else (gh, wg)
            dx = pts @ np.linalg.cholesky(P)[:, :pts.shape[1]].T
            obs = np.cos(m[:2] + dx[:, :2]) @ visible
            z = w@obs
            c = dx.T@(w*(obs-z))
            S = 1 + w@((obs-z)**2)
        m = m + c*((x[j]-z)/S)
        P = P - np.outer(c,c)/S
        floor = min(floor, np.linalg.eigvalsh(P)[0])
        ll -= (np.log(S)+(x[j]-z)**2/S)/2  # constant omitted as in track
        if j == N-1:
            f = m[2]/(2*np.pi)
    k = band-1
    return [m[k], P[k,k], f, ll, relative@P@relative], floor, P


def posterior(x, h, start, *args):
    """Inspect the uncompiled function at return to check all six covariance entries."""
    # Match Numba's float64 promotion in the innovation even under NumPy 2.
    x = x.astype(np.float64)
    matrices = []
    def capture(frame, event, _):
        if event == 'return' and frame.f_code is filter_all.py_func.__code__:
            state = frame.f_locals
            A,B,C,D,E,G = (state[k] for k in 'ABCDEF')
            matrices.append([[A,D,E],[D,B,G],[E,G,C]])
    old = sys.getprofile()
    try:
        sys.setprofile(capture)
        for i in range(len(x)):
            filter_all.py_func(x[i:i+1], h[i:i+1], start[i:i+1], *args)
    finally:
        sys.setprofile(old)
    return np.array(matrices)


def extend(mat):
    phase, var = np.asarray(mat).T[:2]
    return np.column_stack([mat, np.exp(1j*phase-.5*var)])


def replay(x, h, start, band, sig, rho, size, seed):
    """Match the random stream but use a matrix update and searchsorted CDF."""
    rng = np.random.RandomState(seed)
    U = start + rng.randn(size, 3) @ np.linalg.cholesky(P0).T
    w = np.full(size, 1./size)
    L = drive(sig, rho)
    for j in range(INIT, N+h):
        U = U@F.T + rng.randn(size, 4) @ L.T
        z = np.cos(U[:, :2]) @ [j < N or band == 2, j < N or band == 1]
        w *= np.exp(-.5*(x[j]-z)**2)
        w /= w.sum()
        if 1/(w@w) < size/2 and j < N+h-1:
            ranks = (rng.rand()+np.arange(size))/size
            U = U[np.searchsorted(w.cumsum(), ranks)]
            w.fill(1./size)
    return w @ np.exp(1j*U[:, band-1])


def check():
    rng = np.random.default_rng(357021)
    h = np.array([-96, 0, 16, 64, 128])
    cases = [(0., 0.), (.00015, .6), (.0004, 1.)]
    fields = ['phase', 'phase_var', 'prefix_frequency', 'll', 'relative_var', 'phasor',
              'full_covariance_python_path']
    err = np.zeros((3, len(fields)))
    floor, replay_err = 1., 0.
    mc = {128: [], 1024: []}
    for b in (1, 2):
        j = np.arange(N+141)
        a = .37*j + .04*rng.normal(size=(len(h),len(j))).cumsum(1)
        x = (np.cos(a)*((j<N) | (b==2)) + np.cos(2*a+.7)*((j<N) | (b==1))
             + rng.normal(size=a.shape)).astype('f')
        start = initialize(x)
        tail = np.where(j >= N+h[:,None], np.nan, x)
        np.testing.assert_array_equal(start, initialize(tail))
        for kind in range(3):
            for s, r in cases:
                y = filter_all(x, h, start, b, kind, s, r)
                np.testing.assert_array_equal(y, filter_all(tail, h, start, b, kind, s, r))
                pre = filter_all(x, np.minimum(h, 0), start, b, kind, s, r)
                np.testing.assert_array_equal(y[:,2], pre[:,2])
                ref, eig, cov = zip(*(reference(*row,b,kind,s,r) for row in zip(x,h,start)))
                floor = min(floor, min(eig))
                dP = abs(posterior(x,h,start,b,kind,s,r)-cov).max()
                err[kind] = np.maximum(err[kind], np.r_[abs(extend(y)-extend(ref)).max(0), dP])
        args = (b, .00015, .6, 256, 14200)
        out = pf(x,h,start,*args)
        np.testing.assert_array_equal(out, pf(tail,h,start,*args))
        ref = [replay(*row,*args[:-1],args[-1]+i) for i,row in enumerate(zip(x,h,start))]
        replay_err = max(replay_err, abs(out-ref).max())
        for M in mc:
            draws = [pf(x,h,start,b,.00015,.6,M,20100+100*i) for i in range(8)]
            mc[M].extend(np.var(draws,axis=0,ddof=1))
    rms = {M: np.sqrt(np.mean(v)) for M,v in mc.items()}
    if not (floor > 0 and err.max() < 1.e-9 and replay_err < 1.e-9 and rms[1024] < rms[128]):
        raise AssertionError((floor,err,replay_err,rms))
    return dict(bands=[1,2], horizons=h.tolist(), sig_rho=cases,
                track_rows_per_method=2*len(h)*len(cases),
                max_abs_error={k: dict(zip(fields,v)) for k,v in zip(METHODS,err)},
                min_reference_posterior_eigenvalue=floor, nan_tail_invariant=True,
                prefix_frequency_invariant=True, pf256_max_abs_replay_error=replay_err,
                pf_mc_rms_around_mean_8_seeds=rms)


if __name__ == '__main__':
    report = json.dumps(check(), indent=2, allow_nan=False)
    OUT.mkdir(exist_ok=True)
    (OUT/'check_filters.json').write_text(report+'\n', encoding='utf8')
    print(report)
