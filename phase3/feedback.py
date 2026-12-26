"""One common forcing activates the v derivative without changing the stiffness."""
import math
import json
import torch
from phase3.run import choose, rate
from phase3.example import U, A, B, prefix, simulate


def coeff(arm, force):
    # Compute the derivative wrt the single driven gradient, including the
    # time-varying bias correction of both optimizers over the 15 updates.
    m34 = -.09+.1*force
    v34 = .999*.02+.001*force**2
    fixed = feedback = 0.
    for t in range(34,49):
        c2 = 1-.999**t
        eps = 1e-8*math.sqrt(c2)
        rect = 1.
        if arm == 'R':
            rho0 = 2/(1-.999)-1
            rho = rho0-2*t*.999**t/c2
            rect = math.sqrt((rho-4)*(rho-2)*rho0/((rho0-4)*(rho0-2)*rho))
            eps = 1e-8
        s = math.sqrt(v34*.999**(t-34))
        a = rate(t, arm)*rect*math.sqrt(c2)/((1-.9**t)*(s+eps))
        fixed += a*.9**(t-34)*.1
        feedback += a*.9**(t-34)*.001*force*m34/v34*(s/(s+eps))
    return dict(external=fixed, full=fixed-feedback)


def check(arm, force=-2.):
    pre = prefix(arm)
    w, g = pre[2:]
    zero = torch.zeros_like(g)
    k0 = coeff(arm, 0.)['full']
    response = {}
    for k, strength in coeff(arm, force).items():
        ratio = strength/k0
        response[k] = (1-(1-A)*ratio, B*ratio)
    rows = []
    for virtual in (-1,1):
        means = {'pool': U[:,0]+force*torch.ones_like(g)}
        for k, (mu, nu) in response.items():
            adj = simulate(arm, pre, virtual, zero, adjoint=True, drive=force, external=(k=='external'))
            torch.testing.assert_close(adj, mu*U[:,0]+nu*virtual*U[:,1], atol=1e-12, rtol=1e-12)
            means[k] = adj
        alpha, choices, _ = choose(w, g, zero, means)
        assert alpha == .1
        radius = math.sin(alpha)*float((w-g*(g@w)/(g@g)).norm())
        for real in (-1,1):
            ce = {k:simulate(arm, pre, real, choices[k]-w, drive=force) for k in means}
            rows.append((real==virtual,{k:(ce['pool']-v)/radius for k, v in ce.items()}))
    a,b = response['full']
    result = dict(response=response, cases=[])
    for p in [.5,.65,.8,.9,1.]:
        case = dict(p=p)
        for k, (c,d) in response.items():
            predicted = (a*c+(2*p-1)*b*d)/math.hypot(c,d)-a
            observed = sum((p if same else 1-p)*row[k]/2 for same, row in rows)
            case[k] = observed
            assert abs(observed-predicted) < 2e-5
        result['cases'].append(case)
        if p==.9 and force==-2.:
            assert case['full']>0>case['external']
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps({arm:check(arm) for arm in ('W','R')},indent=2))
