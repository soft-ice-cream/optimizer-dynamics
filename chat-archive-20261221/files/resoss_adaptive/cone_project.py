"""Project arbitrary complex scores onto the closed two-clock coefficient region.

The exact squared-error guarantee is for targets inside the same region. The
full working likelihood uses different information matrices, so its distance
to the region is measured separately. Only the predeclared positive prefix
is regenerated, with exactly the same seeds as in cone_test.py.
"""
from cone_test import ROOT, PATH, np, li, cone, metrics, save, record, REPS, BUDGETS, SETTINGS

PREFIX = 4096


def vertices(z):
    """The closed convex hull of 0 and two extreme directions for each clock."""
    _, a, c, _, tau = z
    return cone.CAP*np.column_stack([np.zeros(len(a)), a+c, tau*a+c])


def cross(a, b):
    return a.real*b.imag-a.imag*b.real


def project_points(V, x):
    """Exact Euclidean projection of x[j] onto conv(V[j]). The first vertex must be 0."""
    assert V.ndim == 2 and x.shape == (len(V),) and not V[:, 0].any()
    inside = np.zeros(len(x), dtype=bool)
    best = np.zeros_like(x)
    dist = abs(x)**2
    for j in range(V.shape[1]):
        a = V[:, j]
        for k in range(j+1, V.shape[1]):
            b = V[:, k]
            d = b-a
            length = abs(d)**2
            rhs = (d.conj()*(x-a)).real
            weight = np.divide(rhs, length, out=np.zeros_like(length), where=length > 0.)
            q = a + np.clip(weight, 0., 1.)*d
            delta = abs(q-x)**2
            mask = delta < dist
            best[mask] = q[mask]
            dist[mask] = delta[mask]
            if j == 0:
                continue
            det = cross(a, b)
            orientation = np.sign(det)
            u, v = orientation*cross(x, b), orientation*cross(a, x)
            inside |= (det != 0.) & (u >= 0.) & (v >= 0.) & (u+v <= abs(det))
    return np.where(inside, x, best)


def project(z, x):
    """Apply a training-free postprocessing step to a vector of unbounded predictions."""
    return project_points(vertices(z), x)


def check():
    rng = np.random.default_rng(919010000)
    V = rng.normal(size=(4096, 5))+1j*rng.normal(size=(4096, 5))
    V[:, 0] = 0.
    V[:32] = 0.
    V[32:64] = V[32:64].real
    V[64:128, 3:] = V[64:128, 1:3]
    x = rng.normal(size=len(V))+1j*rng.normal(size=len(V))
    q = project_points(V, x)
    r = (x-q)[:, None]
    optimality = ((V-q[:, None])*r.conj()).real.max()
    idempotence = abs(project_points(V, q)-q).max()
    rot = np.exp(1j*rng.normal(size=len(V)))
    equivariance = abs(project_points(V*rot[:, None], x*rot)-q*rot).max()
    w = rng.random(V.shape)
    v = (w*V).sum(1)/w.sum(1)
    feasible = abs(project_points(V, v)-v).max()
    checks = dict(kkt=optimality, idempotence=idempotence, equivariance=equivariance, feasible=feasible)
    assert max(checks.values()) < 1.e-11
    record("cone_project_check", checks)
    return checks


def run():
    print(check(), flush=True)
    records = []
    for i, (name, eps, lam, _) in enumerate(SETTINGS):
        for j in range(REPS):
            with np.load(PATH/f"{name}_{j:02d}.npz", allow_pickle=False) as f:
                seed = 910000000+i*3000000+j*100000
                assert int(f["seed"]) == seed
                keys = list(f["keys"])
                pred = dict(zip(keys, f["pred1"][:PREFIX].T))
            x = li.hs.measured(PREFIX, seed+20000, eps, False, True, lam)
            coords = li.coordinates(x, eps, lam)
            z = cone.variables(coords)
            V = vertices(z)
            dense = li.integrate(coords, directions=256)
            assert abs(li.score(x, eps, lam)-pred["analytic"]).max() < 1.e-12
            assert abs(li.integrate(coords)-pred["fast"]).max() < 1.e-12
            for target, y in (("analytic", pred["analytic"]), ("matched", dense)):
                floor = np.sum(abs(y-project_points(V, y))**2)/np.sum(abs(y)**2)
                if target == "matched":
                    assert floor < 1.e-18
                for key, score in pred.items():
                    method, _, n = key.partition("_")
                    q = project_points(V, score)
                    mse, angle, direction = metrics(score, y)
                    cmse, cangle, cdirection = metrics(q, y)
                    displacement = np.sum(abs(score-q)**2)/np.sum(abs(y)**2)
                    margin = displacement-2*np.sqrt(displacement*floor)
                    assert mse-cmse >= margin-1.e-12
                    if method in ("cone", "initial"):
                        assert displacement < 1.e-19
                    records.append(dict(case=name, rep=j, target=target, labels=n or 0, key=method, floor=floor,
                        mse=mse, projected=cmse, angle=angle, projected_angle=cangle, direction=direction,
                        projected_direction=cdirection, cost=displacement, bound=margin, improvement=mse-cmse))
        print(name, flush=True)
    save("cone_projection", records)
    stats = []
    for name, _, _, _ in SETTINGS:
        for target in ("analytic", "matched"):
            subset = [r for r in records if r["case"] == name and r["target"] == target]
            for method, labels in dict.fromkeys((r["key"], r["labels"]) for r in subset):
                rows = [r for r in subset if r["key"] == method and r["labels"] == labels]
                assert len(rows) == REPS
                avg = {k:np.mean([r[k] for r in rows]) for k in tuple(rows[0].keys())[5:]}
                stats.append(dict(case=name, target=target, labels=labels, key=method,
                                  sufficient=sum(r["bound"] > 1.e-12 for r in rows), **avg))
    save("cone_projection_stats", stats)


if __name__ == "__main__":
    run()
