"""Supervised symmetric graph encoders using only the observed node histories.

No simulator, latent targets, fitted empty-graph models or evaluation labels
are imported. The feature extractor is fixed. Only graph edge labels enter fit.
"""
import sys
from functools import lru_cache
import numpy as np

# On the laplace01 Windows installation, lazily loaded MKL must initialize
# before torch imports its OpenMP runtime. Do not allow duplicate runtimes.
if sys.platform == "win32" and "torch" not in sys.modules:
    np.linalg.solve(np.eye(1), np.ones(1))
import torch
from torch import nn
import torch.nn.functional as F


def _validate(y):
    y = np.asarray(y)
    if y.ndim != 4 or y.shape[-2:] != (12, 16) or y.shape[1] < 2 or not len(y):
        raise ValueError("Expected observations with shape [batch,n,12,16], n>=2")
    if not np.isfinite(y).all():
        raise ValueError("Non-finite observations")
    return y


def _local(x, r, design, process, noise, trend=0.):
    """Whiten the observed differences and candidate pairwise regressors.

    The tridiagonal smoother represents averaging of a diffusing signal
    over each frame, plus differences of independent measurement noise.
    """
    eye = np.eye(x.shape[-1])
    near = np.eye(len(eye), k=1) + np.eye(len(eye), k=-1)
    sd = np.sqrt(process)
    C = (sd[..., :, None] * sd[..., None, :] * ((2./3.) * eye + near/6.)
         + noise[..., None, None] * (2.*eye - near))
    if trend:
        C += trend**2 * r[..., :, None] * r[..., None, :]
    A = np.concatenate((x[..., None], .03 * r[..., None], design.swapaxes(-1, -2)), -1)
    V = A.swapaxes(-1, -2) @ np.linalg.solve(C, A)
    H = V[..., 2:, 2:]
    return (V[..., 2:, 0], np.diagonal(H, axis1=-2, axis2=-1),
            V[..., 2:, 1], V[..., 0, 0] / len(eye), H)


def _features(y, signed):
    """Observation-only signal processing, shared by the supervised models."""
    if signed:
        y = np.sign(y)
    n = y.shape[1]
    fft = np.fft.rfft(np.asarray(y, dtype=np.float64), axis=-1) / 16.
    z = np.sqrt(2.) * fft[..., 1]
    noise = np.clip(np.mean(np.abs(fft[..., 4:8])**2, axis=(-2, -1)), .00025, .05)
    radius = np.sqrt(np.maximum(np.abs(z)**2 - noise[..., None], .04))
    phase = np.angle(z)
    dphase = np.angle(z[..., 1:] * np.conj(z[..., :-1]))
    r = .5 * (radius[..., 1:] + radius[..., :-1])
    mid = np.exp(1j * (phase[..., :-1] + .5 * dphase))
    # Direction i<-j. All other interactions and their signs are unknown.
    rel = mid[:, None, :, :] * mid[:, :, None, :].conj()
    reg = .03j * rel * r[:, None, :, :]
    eye = np.eye(n)
    reg *= (1. - eye)[None, :, :, None]
    dr = np.diff(radius, axis=-1)
    # Fixed regularizers in units of these sampled waveforms. These are not
    # per-trajectory generating parameters; no gamma, F, clock or lam is read.
    heat = np.full_like(r, .004)
    spin = heat + .06 * r**2
    sr, er, tr, nr, gr = _local(dr, r, reg.real, heat, noise)
    sp, ep, tp, nt, gp = _local(r * dphase, r, reg.imag, spin, noise, .045)
    # Leave-one-out linear MMSE feature for the nominal centered edge prior.
    # With p=1/2 each other binary edge has variance 1/4.
    gram = gr + gp
    rhs = (sr + sp + .25 * tr - .5 * gram.sum(-1))
    Q = np.linalg.solve(eye + .25 * gram, np.broadcast_to(eye, gram.shape))
    mmse = (Q @ rhs[..., None])[..., 0] / np.diagonal(Q, axis1=-2, axis2=-1)
    local = np.stack((r.mean(-1) - 1., np.sqrt(noise)*8., np.std(radius, -1)*5.,
                      np.std(dphase, -1)*3., dphase.mean(-1)*4., np.log1p(nr),
                      np.log1p(nt), np.mean(dr, -1)*20.), -1)
    src = np.broadcast_to(local[:, :, None, :], (*sr.shape, local.shape[-1]))
    dst = src.swapaxes(1, 2)
    base = np.stack((sr, sp, er, ep, tr, tp, mmse,
                     rel.real.mean(-1), rel.imag.mean(-1)), -1)
    feats = np.concatenate((base, src, dst), axis=-1)
    g = np.stack((gr, gp), axis=-1)
    # The edge cannot act as its own competing neighbor.
    g *= (1. - eye)[None, None, :, :, None]
    return (np.clip(feats, -30., 30.).astype(np.float32),
            np.clip(g, -20., 20.).astype(np.float32))


def _pack(y, signed, batch=128):
    parts = [_features(y[j:j+batch], signed) for j in range(0, len(y), batch)]
    return tuple(torch.from_numpy(np.concatenate(items, 0)) for items in zip(*parts))


def _mlp(nin, width, nout, drop):
    return nn.Sequential(nn.Linear(nin, width), nn.ELU(), nn.Dropout(drop),
                         nn.Linear(width, nout))


class _NRI(nn.Module):
    """Supervised NRI encoder adapted to directed cycle-level edge statistics."""
    def __init__(self, num_features, width, drop):
        super().__init__()
        self.edge1 = _mlp(num_features, width, width, drop)
        self.node = _mlp(width, width, width, drop)
        self.edge2 = _mlp(3 * width, width, 1, drop)

    def forward(self, x, gram):
        n = x.shape[1]
        eye = torch.eye(n, device=x.device)[None, :, :, None]
        e = F.elu(self.edge1(x)) * (1. - eye)
        v = F.elu(self.node(e.sum(2) / (n-1)))
        i = v[:, :, None, :].expand_as(e)
        score = self.edge2(torch.cat((e, i, i.transpose(1, 2)), -1)).squeeze(-1)
        return score + score.transpose(1, 2)


class _Vector(nn.Module):
    """Recurrent edge-to-node-to-edge messages in the observation design basis."""
    def __init__(self, num_features, width, drop):
        super().__init__()
        self.gates = _mlp(num_features - 6, width, 7, drop)
        nn.init.zeros_(self.gates[-1].weight)
        nn.init.zeros_(self.gates[-1].bias)

    def potentials(self, x):
        # Shared directional edge network. Two learned channels for each
        # of the observed radial and tangential responses.
        raw = self.gates(x[..., 6:])
        gain = 1.8 * torch.sigmoid(raw[..., :2] - .2)
        damping = 1.8 * torch.sigmoid(raw[..., 2:4] - .6)
        drift = .25 + .5 * torch.tanh(raw[..., 4])
        bias = .25 * raw[..., 5]
        decay = .8 * torch.sigmoid(raw[..., 6] - 1.)
        loc = ((x[..., :2] * gain - .5 * x[..., 2:4] * damping).sum(-1)
               + x[..., 4] * drift + bias)
        return loc, damping, decay

    def forward(self, x, gram):
        loc, damping, decay = self.potentials(x)
        # Gram contractions implement outgoing projection of the summed
        # neighbor regressors without materializing each time series again.
        H = (gram * damping[..., None, :]).sum(-1)
        H2 = H.square()
        prob = torch.full_like(loc, .5)
        for _ in range(4):
            pressure = (H @ prob.unsqueeze(-1)).squeeze(-1)
            variance = (H2 @ (prob * (1.-prob)).unsqueeze(-1)).squeeze(-1)
            directed = (loc - pressure) * torch.rsqrt(1. + decay * variance)
            logits = directed + directed.transpose(1, 2)
            prob = .5 * (prob + torch.sigmoid(logits))
        return logits


@lru_cache(None)
def _star_cache(n):
    if n > 11:
        raise ValueError("The enumerated node factor is limited to n<=11")
    m = n - 1
    nodes = torch.arange(n)[:, None]
    neighbors = torch.arange(n).expand(n, n)[~torch.eye(n, dtype=torch.bool)].view(n, m)
    bits = ((torch.arange(1 << m)[:, None] >> torch.arange(m)) & 1).float()
    both = torch.cat((bits, 1.-bits), dim=1)
    squares = (bits[:, :, None] * bits[:, None, :]).view(1 << m, m*m)
    return nodes, neighbors, bits.T.contiguous(), squares.T.contiguous(), both


def star_logits(loc, gram, rounds=4):
    """Unroll binary sum-product with one local factor for each node.

    The log potential at i is loc_i @ A_i - .5*A_i.T @ gram_i @ A_i.
    All single-node sums are exact. The graph of factors can contain loops.
    """
    b, n, _ = loc.shape
    nodes, nbr, bits, squares, both = _star_cache(n)
    linear = loc[:, nodes, nbr]
    pair = gram[:, nodes[:, :, None], nbr[:, :, None], nbr[:, None, :]]
    static = linear @ bits - .5 * (pair.reshape(b, n, -1) @ squares)
    incoming = torch.zeros_like(linear)
    for _ in range(rounds):
        weights = torch.softmax(static + incoming @ bits, dim=-1)
        on, off = (weights @ both).clamp_min(1.e-30).log().chunk(2, -1)
        outgoing = on - off - incoming
        messages = torch.zeros_like(loc)
        messages[:, nodes, nbr] = outgoing
        reverse = messages.transpose(1, 2)[:, nodes, nbr]
        incoming = .25 * incoming + .75 * reverse
    return messages + messages.transpose(1, 2)


class _Star(_Vector):
    def forward(self, x, gram):
        loc, damping, decay = self.potentials(x)
        temp = 1. + .4 * (decay - .215)
        root = torch.sqrt(damping.clamp_min(1.e-8) * temp[..., None])
        H = (gram * root[..., None, :] * root[:, :, None, :, :]).sum(-1)
        return star_logits(loc * temp, H)


class _Linear(nn.Module):
    """Low-capacity logistic control trained on the same edge statistics."""
    def __init__(self, num_features, width, drop):
        super().__init__()
        self.coef = nn.Linear(num_features, 1)
        nn.init.zeros_(self.coef.weight)
        nn.init.zeros_(self.coef.bias)

    def forward(self, x, gram):
        s = self.coef(x).squeeze(-1)
        return s + s.transpose(1, 2)


_MODELS = dict(nri=_NRI, vector=_Vector, linear=_Linear, star=_Star)

# Chosen by mean edge BCE across the six development conditions. The
# compact defaults of fit remain available as cheaper comparison models.
VECTOR = dict(kind="vector", width=24, steps=400, lr=.003, drop=.25)
NRI = dict(kind="nri", width=32, steps=400, lr=.003, drop=.25)


def _make(kind, dim, width, drop, seed):
    if kind not in _MODELS:
        raise ValueError("Unknown graph encoder kind")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return _MODELS[kind](dim, width, drop).cpu()


def _edge_idx(n):
    return torch.triu_indices(n, n, offset=1)


def fit(y, labels, seed, kind="vector", steps=220, width=16, bs=48, lr=.004,
        drop=.15, weight_decay=.02, signed=None):
    """Fit on labeled graphs only. Return a dictionary safe for np.savez.

    y[B,n,12,16] is raw or signed. signed=True explicitly takes sign(y).
    labels[B,n*(n-1)//2] must follow np.triu_indices(n,1) order.
    No validation or test data are accepted.
    """
    torch.set_num_threads(1)
    y = _validate(y)
    n = y.shape[1]
    if signed is None:
        signed = bool(np.all((y == 0.) | (np.abs(y) == 1.)))
    labels = np.asarray(labels)
    if labels.shape != (len(y), n * (n-1) // 2) or not np.all((labels == 0.) | (labels == 1.)):
        raise ValueError("Expected binary upper-triangle edge labels")
    if steps <= 0 or bs <= 0:
        raise ValueError("Require positive training steps and batch size")
    x, g = _pack(y, signed)
    t = torch.tensor(labels, dtype=torch.float32)
    i, j = _edge_idx(n)
    net = _make(kind, x.shape[-1], width, drop, seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.04*lr)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed)+1)
        for _ in range(steps):
            ix = torch.from_numpy(rng.integers(len(x), size=bs))
            opt.zero_grad(set_to_none=True)
            logits = net(x[ix], g[ix])[:, i, j]
            loss = F.binary_cross_entropy_with_logits(logits, t[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            schedule.step()
        if not torch.isfinite(loss):
            raise ArithmeticError("Supervised graph training diverged")
    model = dict(kind=kind, features=x.shape[-1], width=width, signed=int(signed),
                 n_train=n, graphs=len(y), steps=steps, seed=int(seed), batch=bs,
                 lr=lr, dropout=drop, weight_decay=weight_decay,
                 num_parameters=sum(p.numel() for p in net.parameters()))
    for name, value in net.state_dict().items():
        model["net_" + name] = value.detach().numpy().copy()
    return model


def predict(y, model, batch=128):
    """Return binary edge logits [B,E] in upper-triangle order, any n>=2."""
    torch.set_num_threads(1)
    y = _validate(y)
    net = _make(str(model["kind"]), int(model["features"]), int(model["width"]), 0., 0)
    weights = {k: torch.tensor(model["net_"+k]) for k in net.state_dict()}
    net.load_state_dict(weights)
    net.eval()
    i, j = _edge_idx(y.shape[1])
    out = []
    with torch.no_grad():
        for b in range(0, len(y), batch):
            x, g = _pack(y[b:b+batch], bool(model["signed"]), batch)
            out.append(net(x, g)[:, i, j].numpy())
    return np.concatenate(out).astype(np.float64)


def reference(y, signed=False, batch=128):
    """Fixed linear MMSE plug-in score used as one of the edge features."""
    y = _validate(y)
    i, j = np.triu_indices(y.shape[1], 1)
    result = []
    for start in range(0, len(y), batch):
        f, _ = _features(y[start:start+batch], signed)
        result.append(f[:, i, j, 6] + f[:, j, i, 6])
    return np.concatenate(result).astype(np.float64)
