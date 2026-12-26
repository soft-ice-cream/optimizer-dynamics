"""A realizable 33-step prefix and an analytically tunable random stiffness problem."""
import copy
import json
import math

import torch
from phase3.run import rate, reverse_step, choose

DT = torch.float64
A, B, C = .2, .3, .7
U = torch.tensor([[1., -1., 0., 0.], [0., 0., 1., -1.]], dtype=DT).T/math.sqrt(2)


def optimizer(arm, theta):
    kw = dict(lr=.001, betas=(.9,.999), eps=1e-8, weight_decay=0., foreach=False)
    if arm == 'R':
        return torch.optim.RAdam([theta], decoupled_weight_decay=True, **kw)
    return torch.optim.AdamW([theta], **kw)


def prefix(arm):
    # Solve the two raw moment constraints using a minimum-norm component plus
    # an orthogonal residual. The 33rd gradient has two unequal pairs.
    g33 = torch.tensor([-.1, -.1, -.2, -.2], dtype=DT)
    i = torch.arange(1,33,dtype=DT)
    w, v = .1*.9**(33-i), .001*.999**(33-i)
    k = w/v
    main = k[:, None]*(-.1-.1*g33)/(w@k)
    orth = (-1.)**i
    orth = orth - k*(w@orth)/(w@k)
    extra = .02-.001*g33.square()-v@main.square()
    assert extra.min() > 0
    earlier = main+orth[:, None]*(extra/(v@orth.square())).sqrt()
    theta = torch.nn.Parameter(torch.zeros(4, dtype=DT))
    opt = optimizer(arm, theta)
    for t, g in enumerate([*earlier, g33], 1):
        old = theta.detach().clone()
        opt.param_groups[0]['lr'] = rate(t, arm)
        theta.grad = g
        opt.step()
    state = opt.state[theta]
    for name, target in [('exp_avg', -.1), ('exp_avg_sq', .02)]:
        torch.testing.assert_close(state[name], torch.full_like(theta, target), rtol=0, atol=1e-14)
    w = theta.detach()-old
    assert min(w)>0 and max(w)-min(w) < 1e-16
    return theta.detach().clone(), copy.deepcopy(opt.state_dict()), w, g33


def stiffness(arm, sign):
    gain = 0.
    for j in range(34,49):
        c = 1-.999**j
        scale = rate(j, arm)*math.sqrt(c)/(1-.9**j)
        eps = 1e-8*math.sqrt(c)
        if arm == 'R':
            inf = 2/(1-.999)-1
            rho = inf-2*j*.999**j/c
            scale *= math.sqrt((rho-4)*(rho-2)*inf/((inf-4)*(inf-2)*rho))
            eps = 1e-8
        gain += .1*.9**(j-34)*scale/(math.sqrt(.02*.999**(j-33))+eps)
    D = torch.tensor([[A, sign*B], [sign*B, C]], dtype=DT)
    eigen = torch.linalg.eigvalsh(D)
    assert 0 < min(eigen) and max(eigen) < 1
    return U@(torch.eye(2,dtype=DT)-D)@U.T/gain


def simulate(arm, pre, sign, delta, adjoint=False, drive=0., external=False):
    center, state, _, _ = pre
    h = stiffness(arm, sign)
    q = torch.nn.Parameter(center+delta)
    opt = optimizer(arm, q)
    opt.load_state_dict(copy.deepcopy(state))
    tape = []
    for j in range(34,49):
        opt.param_groups[0]['lr'] = rate(j, arm)
        g = drive+h@(q.detach()-center) if j == 34 else torch.zeros_like(q)
        q.grad = g
        opt.step()
        if adjoint:
            tape.append((j, opt.state[q]['exp_avg'].clone(), opt.state[q]['exp_avg_sq'].clone(), g))
    logit = 2*U[:,0]@(q.detach()-center)
    objective = math.log1p(math.exp(float(logit)))
    if not adjoint:
        return objective
    terminal = 2*logit.sigmoid()*U[:,0]
    adj = terminal, torch.zeros_like(q), torch.zeros_like(q)
    for j, m, v, g in reversed(tape):
        qp, up, vp, ug = reverse_step(j, arm, 0., m, v, g, adj, external)
        adj = qp+h@ug if j==34 else qp, up, vp
    return adj[0]


def check(arm):
    pre = prefix(arm)
    w, a = pre[2:]
    zero = torch.zeros_like(w)
    records = {}
    for virtual in (-1, 1):
        f = simulate(arm, pre, virtual, zero, True)
        torch.testing.assert_close(f, A*U[:,0]+virtual*B*U[:,1], atol=1e-12, rtol=1e-12)
        alpha, choices, _ = choose(w, a, zero, dict(full=f, pool=U[:,0]))
        assert alpha == .1
        radius = math.sin(alpha)*float((w-a*(a@w)/(a@a)).norm())
        for real in (-1, 1):
            base_ce = simulate(arm, pre, real, zero)
            gains = {}
            for name in ('full', 'pool'):
                delta = choices[name]-w
                gains[name] = (base_ce-simulate(arm, pre, real, delta))/radius
                assert abs(float(a@delta)) < 1e-14
                assert abs(float((w+delta).norm()-w.norm())) < 1e-14
            key = 'same' if virtual==real else 'opposite'
            value = gains['full']-gains['pool']
            if key in records:
                assert abs(records[key]-value) < 1e-8
            records[key] = value
    same, opp = records['same'], records['opposite']
    assert same>0 and opp<0 and same+opp<0
    records['threshold'] = -opp/(same-opp)
    records['iid_balanced'] = (same+opp)/2
    records['iid_biased_p90'] = .82*same+.18*opp
    expected = (1+A/(math.hypot(A,B)+A))/2
    assert abs(records['threshold']-expected) < .001
    # Known symmetric conditional switching law, no access to the realized real sign.
    averaged = []
    for p in (.5, .65, .8, .95, 1.):
        gains = []
        for virtual in (-1, 1):
            mu = A*U[:,0]+virtual*(2*p-1)*B*U[:,1]
            alpha, actions, _ = choose(w, a, zero, dict(full=mu, pool=U[:,0]))
            assert alpha == .1
            for real in (-1, 1):
                val = (simulate(arm, pre, real, actions['pool']-w)
                       -simulate(arm, pre, real, actions['full']-w))/radius
                gains.append(val*(p if real == virtual else 1-p)/2)
        observed = sum(gains)
        predicted = math.hypot(A,(2*p-1)*B)-A
        naive = p*same+(1-p)*opp
        assert abs(observed-predicted)<1e-5
        if .5 < p < 1:
            assert observed > max(0., naive)
        averaged.append(dict(p=p, single=naive, conditional=observed, predicted=predicted))
    records['symmetric_switching'] = averaged
    return records


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps({key:check(key) for key in ('W','R')}, indent=2))
