"""Read-only numerical checks for route_review.md. No training, data fetch or output files."""
import csv
from pathlib import Path
from itertools import product
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

OUT = Path(__file__).resolve().parent / 'out'


def pair_check():
    # Exact two-step trajectories on the full (unfrozen) two-sample model.
    def run(s, eta, beta, signs):
        u = np.array([s, 0.])
        v = np.zeros(2)
        for sig in signs:
            x, y = u
            grad = np.array([np.cos(x)*(.5*y*y-.1*sig*y),
                             (2+np.sin(x))*y + sig*(1-.1*np.sin(x))])
            v = beta*v - eta*grad
            u = u + v
        return u[0]-s

    for s, beta, eta in product((0., .4, -.7), (0., .9), (.01, .1)):
        b = 1-.1*np.sin(s)
        iid = np.mean([run(s, eta, beta, z) for z in product((-1, 1), repeat=2)])
        rr = np.mean([run(s, eta, beta, (z, -z)) for z in (-1, 1)])
        np.testing.assert_allclose([iid, rr-iid],
                [-.5*eta**3*np.cos(s)*b*b, .1*eta**2*np.cos(s)*b], atol=2e-16, rtol=1e-10)
        if (s, beta, eta) == (0., .9, .01):
            print('Two-step tangent displacement IID, RR:', iid, rr)


def normal_check():
    # Full two-phase covariance at fixed s by a matrix Lyapunov solve,
    # independent of the scalar lag-sum expression in the review.
    errors = []
    for s, beta, eta in product((-1., 0., .5, 1.), (0., .5, .9, .95), (.005, .01, .03, .1, .2)):
        a, b = 2+np.sin(s), 1-.1*np.sin(s)
        A = np.array([[1+beta-eta*a, -beta], [1., 0.]])
        kick = np.array([-eta*b, 0.])
        W = np.outer(kick, kick)
        V = solve_discrete_lyapunov(A, W)
        q = A@kick-kick
        Ve = solve_discrete_lyapunov(A@A, np.outer(q, q))
        Vo = A@Ve@A.T+W
        Vr = (Ve+Vo)/2
        D = (1-beta)*(2*(1+beta)-eta*a)
        expected = np.array([eta*b*b*(1+beta)/(a*D), eta**2*b*b/D])
        direct = np.array([V[0, 0], Vr[0, 0]])
        errors.append(np.max(abs(direct/expected-1)))
        if (s, beta, eta) == (0., .9, .01):
            force = direct/2 - np.array([0., .1*eta*b/2])
            print('Phase-averaged normal variance IID, RR:', direct)
            print('Frozen mean tangent gradient IID, RR:', force)
            assert force[0] > 0 > force[1]
    print('Cases, maximum relative discrepancy:', len(errors), max(errors))
    assert max(errors) < 1.e-9


def audit():
    def read(name):
        with (OUT/(name+'.csv')).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    rows = read('primary')
    inside = 0
    for row in rows:
        lo, hi = [100*float(row[key])/float(row['ref']) for key in ('boot_lo', 'boot_hi')]
        if lo >= -.5 and hi <= .5:
            inside += 1
        if row['task']=='Wisconsin':
            print('Wisconsin scaled difference interval (%) vs', row['baseline'], lo, hi)
    print('Intervals inside +/-0.5% of observed reference:', inside, '/', len(rows))
    for row in read('endpoint'):
        if row['task']=='Digits' and row['sampler']=='rr':
            print('Digits RR epoch and gap share (%):',row['epoch'],row['gap_pct'])
    for task in range(3):
        with np.load(OUT/f'data_{task}_500.npz') as d:
            print('Task, #parameters and #validation:', task, d['s'].shape[1],len(d['xv']))


if __name__ == '__main__':
    pair_check()
    normal_check()
    audit()
