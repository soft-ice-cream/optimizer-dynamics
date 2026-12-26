"""CPU float64 oracle for the step-33 intervention. Run python -Bm phase3.check."""
import json
import math
import torch


def problem():
    # Scale two columns near epsilon to distinguish the optimizers' denominators.
    rng = torch.Generator().manual_seed(11083)
    draw = lambda *shape: torch.randn(*shape, generator=rng, dtype=torch.float64)
    scales = torch.tensor([1.e-8, 3.e-7, .003, .4, .9], dtype=torch.float64)
    return draw(5), draw(49, 7, 5) * scales, draw(49, 7), draw(5, 5)


def loss(q, a, b):
    return (a @ q + b).cosh().log().mean()


def terminal(q, probe):
    return torch.logsumexp(probe @ q, dim=0)


def oracle(arm, wd, data, rate):
    """Record genuine torch.optim inputs and outputs, including a 33-step prefix."""
    init, matrices, offsets, _ = data
    q = torch.nn.Parameter(init.clone())
    kwargs = dict(lr=.001, weight_decay=wd, foreach=False)
    opt = (torch.optim.RAdam([q], decoupled_weight_decay=True, **kwargs)
           if arm == 'R' else torch.optim.AdamW([q], **kwargs))
    states, batches = {}, {}
    for t in range(1, 49):
        eta = rate(t, arm)
        expected = .001 if arm == 'R' or (arm == 'P' and 2 <= t <= 32) else .001*t/225
        assert math.isclose(eta, expected, rel_tol=1.e-13), (arm, t, eta, expected)
        opt.param_groups[0]['lr'] = eta
        a, b = matrices[t], offsets[t]
        q.grad, = torch.autograd.grad(loss(q, a, b), q)
        if t >= 34:
            # Analytic Hessian of the batch loss at the pre-update parameters.
            diag = (1 - (a @ q.detach() + b).tanh().square()) / len(b)
            batches[t] = (q.grad.clone(), a.T @ (diag[:, None] * a))
        opt.step()
        if t >= 33:
            s = opt.state[q]
            assert s['step'].item() == t
            states[t] = q.detach().clone(), s['exp_avg'].clone(), s['exp_avg_sq'].clone()
    return states, batches


def unroll(arm, wd, data, rate, states, external):
    """Differentiate the whole suffix without calling the hand-written adjoint."""
    _, matrices, offsets, probe = data
    q, m, v = (x.clone().requires_grad_() for x in states[33])
    nodes = [q, m, v]
    for t in range(34, 49):
        g, = torch.autograd.grad(loss(q, matrices[t], offsets[t]), q, create_graph=True)
        m = .9*m + (1-.9)*g
        v = .999*v + (1-.999)*g.square()
        denom_state = v.detach() if external else v
        update = m / (1-.9**t)
        if arm == 'R':
            rho_inf = 2/(1-.999)-1
            rho = rho_inf - 2*t*(.999**t)/(1-.999**t)
            assert rho > 5
            rect = math.sqrt((rho-4)*(rho-2)*rho_inf/((rho_inf-4)*(rho_inf-2)*rho))
            update = update * rect * math.sqrt(1-.999**t) / (denom_state.sqrt()+1.e-8)
        else:
            update = update / ((denom_state/(1-.999**t)).sqrt()+1.e-8)
        eta = rate(t, arm)
        q = (1-eta*wd)*q - eta*update
        # Branch after q uses these moments. State adjoints at t must count only
        # their use by steps > t; otherwise the same-step q update is counted twice.
        m, v = m.clone(), v.clone()
        nodes.extend((q, m, v))
        for val, ref in zip((q, m, v), states[t], strict=True):
            torch.testing.assert_close(val.detach(), ref, rtol=5.e-11, atol=1.e-27)
    bars = torch.autograd.grad(terminal(q, probe), nodes, allow_unused=True)
    return [torch.zeros_like(node) if bar is None else bar
            for node, bar in zip(nodes, bars, strict=True)]


def check():
    from phase3.run import reverse_step, rate
    data = problem()
    results = {}
    for arm, wd in [('W', .05), ('R', .05), ('P', 0.)]:
        states, batches = oracle(arm, wd, data, rate)
        directions = []
        for external in (False, True):
            bars = unroll(arm, wd, data, rate, states, external)
            adj = tuple(x.clone() for x in bars[-3:])
            worst = 0.
            for t in range(48, 33, -1):
                _, m, v = states[t]
                g, h = batches[t]
                dq, dm, dv, ug = reverse_step(t, arm, wd, m, v, g, adj, external)
                if external and dv is None:
                    dv = torch.zeros_like(v)
                adj = dq + h @ ug, dm, dv
                k = 3*(t-34)
                for got, ref in zip(adj, bars[k:k+3], strict=True):
                    torch.testing.assert_close(got, ref, rtol=2.e-10, atol=2.e-12)
                    worst = max(worst, ((got-ref).abs()/(1+ref.abs())).max().item())
            directions.append(adj[0])
            results[arm + ('_external' if external else '_full')] = worst
        # Require a nontrivial contribution from second-moment feedback in this fixture.
        assert (directions[0]-directions[1]).norm().item() > 1.e-6
    return results


if __name__ == '__main__':
    print(json.dumps(check(), sort_keys=True, allow_nan=False))
