"""A -> 0 comparison using an independent analytic microstep tangent."""
from common import np, save
from period_core import draws, S
from period_shift import mask
from etaudit_transport import FixedSign
from etaudit_affine import frozen, green_control, real
from ends_transport import couple, prep, initial, ori
from ends_feedback import bundle

SEED = 2970000000


def analytic(d, i, m, tau, initial_data, shared, kind):
    K = d[7].shape[1]
    x = initial_data['x'][i].copy()
    t = -initial_data['v'][i].copy()
    temp, gam, det, speed, sig = [v[i] for v in d[2:7]]
    z, clock, sensor = [v[i] for v in d[7:]]
    sensor = sensor[..., 0]+1j*sensor[..., 1]
    eps = tau/K
    h = eps/S
    omega = 2.*np.pi*np.array([1, m])/S
    g = np.exp(-2.*gam*h)
    beta = np.sqrt(temp*(1.-g*g))
    score = -initial_data['div'][i]
    for k in range(K):
        mod = frozen(m, x, temp*gam, speed, sig, eps, shared, False)
        u = green_control(mod, real(t), K-k, kind).reshape((-1, S))
        v = u[[2, 2]] if shared else u[2:]
        score += (z[k]*u[:2]).sum()+(clock[k, :len(u)-2]*u[2:]).sum()
        r = np.zeros(2, complex)
        for j in range(S):
            if j%2 == 0:
                r += (4./S)*np.exp(-1j*omega*j)*t.real
            q = np.sqrt(2.)*x.real
            assert abs(q).max() <= 4.
            f = np.array([m*q[0]**(m-1)*q[1], q[0]**m])
            angle = omega+h*det+np.sqrt(h)*speed*clock[k, :, j]
            w = np.exp(1j*angle)
            x = w*(x.real+1j*g*x.imag-1j*beta*z[k, :, j]/np.sqrt(2.))
            t = w*(t.real+1j*g*t.imag+1j*(g*h*(.5 if k == j == 0 else 1.)*f+
                         beta*u[:2, j])/np.sqrt(2.))-1j*np.sqrt(h)*speed*v[:, j]*x
        score += np.sum((r.conj()*sensor[k]).real/sig)
    return score


def run():
    rows = []
    for m in (1, 2, 3):
        for K, tau in ((12, .03), (12, 1./12.), (48, 1./48.)):
            seed = SEED+10000*m+10*K+int(100*tau)
            n = 12
            d = draws(n, K, m, seed)
            a = prep(d, m, tau)
            shared = mask(d)
            x = a['x']
            open_tangent = ori.labels(d, m, 0., tau)[1]
            for tag in ('open', 'average', 'exact'):
                if tag == 'open':
                    ref = open_tangent
                else:
                    ref = np.array([analytic(d, i, m, tau, a, shared[i], tag) for i in range(n)])
                for amp in (1.e-2, 1.e-3, 1.e-4, 1.e-5):
                    def one(s):
                        if tag == 'open':
                            _, M, T = couple(d, m, tau, FixedSign(s), amp=amp)
                        else:
                            b = bundle(d, m, tau, FixedSign(s), amp=amp, cap=1., kind=tag)
                            M, T = b['M'], b['Tp' if s > 0 else 'Ta']
                        return T/amp, M
                    pos, weight = one(1)
                    neg, _ = one(-1)
                    denom = 1.+np.sqrt(np.mean(ref**2))
                    e = lambda q: np.sqrt(np.mean((q-ref)**2))/denom
                    row = dict(seed=seed, m=m, K=K, tau=tau, method=tag, amp=amp,
                             right=e(pos), either=e(.5*(pos+neg)), M=np.max(abs(weight-1.)),
                             vs_open=e(open_tangent), ref_sd=np.std(ref))
                    rows.append(row)
                    if amp == 1.e-5:
                        assert row['either'] < 1.e-6, row
    save('etaudit_near', rows)
    for amp in sorted(set(q['amp'] for q in rows)):
        print(amp, *(max(q[k] for q in rows if q['amp']==amp) for k in ('right','either','M')), flush=True)


if __name__ == '__main__':
    run()
