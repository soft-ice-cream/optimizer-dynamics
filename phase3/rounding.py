"""Certify initialization bounds without storing model parameters. No dataset or training."""
import json
import math
import numpy as np
import torch
import train
from phase3.initial import ROOT, SEEDS, digest, bins


def two_roundings(seed):
    # Reproduce creation order. The module registers cls and pos as direct parameters,
    # so parameter iteration lists them first, although the patch layer is drawn first.
    torch.manual_seed(seed)
    params = dict(train.ViT().named_parameters())
    torch.manual_seed(seed)
    once, twice = [], []
    for name, p in params.items():
        if name in ('cls', 'pos'):
            continue
        if 'norm.' in name or '.ff.0.' in name:
            x = y = torch.ones_like(p) if name.endswith('.weight') else torch.zeros_like(p)
        else:
            if name.endswith('.weight'):
                fan = math.prod(p.shape[1:])
            bound = float(np.float32(1/math.sqrt(fan)))
            sample = torch.rand(p.shape)
            code = sample*(2.**24)
            assert torch.equal(code,code.floor())
            x = (sample.double()*(2*bound)-bound).float()
            y = sample*(2*bound)-bound
        if name == 'patch.bias':
            # Advance the same CPU generator through the Gaussian draws.
            torch.randn(1,1,192)
            torch.randn(1,65,192)
        once.append(x.reshape(-1))
        twice.append(y.reshape(-1))
    token = torch.cat([params[k].detach().flatten() for k in ('cls','pos')]).numpy()
    return torch.cat(once).numpy(), torch.cat(twice).numpy(), token


def check():
    ref = json.loads((ROOT/'initial-reference.json').read_text())['seeds']
    cpu = json.loads((ROOT/'initial-cpu.json').read_text())['seeds']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    for i in SEEDS:
        a, b = ref[str(i)], cpu[str(i)]
        x, y, token = two_roundings(i)
        for power in (16,18,20,22):
            name = str(power)
            offsets = a['offsets'][name]
            assert len(offsets)==396 and min(offsets)>=0 and max(offsets)<32
            mark = bins(token, power, offsets)[1]
            assert mark == a['bins'][name] == b['bins'][name]
            if digest(token)==a['tokens']:
                assert bins(token, power, None)[0]==offsets
        assert digest(x) == b['rest'] and digest(y) == a['rest'], i
        assert len(x)==b['n_rest']==a['n_rest']==5350090
        assert a['n_token']==b['n_token']==12672
        assert a['bins']['22']==b['bins']['22']
        diff = np.abs(x.astype(np.float64)-y.astype(np.float64))
        assert diff.max() <= 2.**-26
        # Check the fingerprints against the actual training-start records.
        for label, source in [('cpu', b),('cuda', a)]:
            for f in (ROOT/label).glob(f'choose-*-{i}.json'):
                d = json.loads(f.read_text())
                assert d['init']==source['init'], (f.name,'different random start from fingerprint job')
        print(i, 'rounding matches both', int(np.count_nonzero(diff)), 'differing non-token entries',
              'max', float(diff.max()), 'token bound', 2.**-22)


if __name__=='__main__':
    check()
