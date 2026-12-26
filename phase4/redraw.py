"""Redraw the random orders, check overlap and RNG states without downloading CIFAR.

The Windows CUDA job initializes parameters on CPU first. The two runtimes'
uniform initializations need not have bytewise equal rounding, as in phase 3.
No weights or images are written by this utility.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from phase3.rounding import two_roundings
from phase3.initial import digest, bins
from phase4.audit import load_panel
import train

ROOT=Path(__file__).resolve().parent


def redraw(seed,indices=range(4)):
    order=torch.randperm(45000,generator=torch.Generator().manual_seed(10000+seed))
    all_ids=set(order.tolist())
    prior=set(order[:6600].tolist())
    static=set(order[6600:10000].tolist())
    pool=order[10000:]
    assert len(all_ids)==45000 and not (prior & static) and not (set(pool.tolist()) & (prior|static))
    seen,probes,marks=[],[],[]
    for i in indices:
        index=seed*10+i
        g=torch.Generator().manual_seed(10**7+index)
        a=torch.Generator().manual_seed(2*10**7+index)
        ids=pool[torch.randperm(35000,generator=g)[:3400]]
        suffix=set(ids[:3000].tolist())
        probe=set(ids[3000:].tolist())
        assert len(suffix)==3000 and len(probe)==400 and not (suffix&probe)
        assert not ((suffix|probe)&(static|prior))
        seen.append(suffix|probe)
        probes.append(probe)
        for _ in range(17):
            torch.randint(9,(2,200),generator=a)
            torch.rand(200,1,1,1,generator=a)
        marks.append(dict(ids=digest(ids),suffix_ids=digest(ids[:3000]),
                          probe_ids=digest(ids[3000:]),crop_rng=digest(a.get_state())))
    overlap=lambda sets: [[len(x&y) for y in sets] for x in sets]
    fields=dict(order=digest(order),overlap=overlap(seen),probe_overlap=overlap(probes),
                probe_in_preview=[len(x&(seen[0]|seen[1])) for x in probes[2:]])
    return fields, marks


def initialize(seed, ref=None):
    torch.manual_seed(seed)
    flat=torch.cat([p.detach().flatten() for p in train.ViT().parameters()]).numpy()
    x,y,tokens=two_roundings(seed)
    assert len(tokens)==12672 and len(x)==len(y)==5350090
    assert np.array_equal(flat[:len(tokens)],tokens)
    native=flat[len(tokens):]
    assert np.array_equal(native,x) or np.array_equal(native,y)
    assert np.abs(x.astype(np.float64)-y.astype(np.float64)).max()<=2.**-26
    offsets,mark=bins(tokens,22,ref['offsets'] if ref else None)
    record=dict(init=digest(flat),offsets=offsets,token_bin=mark,
                uniform_once=digest(x),uniform_twice=digest(y))
    if ref:
        for k in ('token_bin','uniform_once','uniform_twice'):
            assert record[k]==ref[k],(seed,k)
    return record


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--write-reference',action='store_true')
    p.add_argument('--native',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    refpath=ROOT/'cuda-starts.json'
    if args.write_reference:
        values={str(s):initialize(s) for s in range(6801,6809)}
        with refpath.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(values,separators=(',',':'),sort_keys=True)+'\n')
    ref=json.loads(refpath.read_text(encoding='utf8'))
    panels={k:load_panel(ROOT/k,partial=True)[0] for k in ('cpu','cuda')}
    n=0
    for seed in range(6801,6809):
        fields,marks=redraw(seed)
        local=initialize(seed,ref[str(seed)])['init']
        if args.native=='cuda':
            assert ref[str(seed)]['init']==local
        for platform,entries in panels.items():
            for arm in 'WR':
                if (arm,seed) not in entries:
                    continue
                j=entries[arm,seed]
                assert j['backend']==platform
                if platform==args.native:
                    assert j['init']==local,(platform,arm,seed)
                if platform=='cuda':
                    assert j['init']==ref[str(seed)]['init']
                for k in fields:
                    assert fields[k]==j[k],(k,arm,seed)
                for expected,d in zip(marks,j['draws'],strict=True):
                    assert all(d[k]==v for k,v in expected.items()),(seed,d['i'])
                n+=1
    nextra=0
    for fn in sorted((ROOT/'extra').glob('extra-*.json')):
        j=json.loads(fn.read_text(encoding='utf8'))
        assert j['backend']=='cpu' and j['seed'] in (6807,6808)
        fields,marks=redraw(j['seed'],range(4,6))
        if args.native=='cpu':
            assert initialize(j['seed'],ref[str(j['seed'])])['init']==j['init']
        for k in fields:
            assert fields[k]==j[k],(k,j['arm'],j['seed'])
        for i,(expected,d) in enumerate(zip(marks,j['draws'],strict=True),4):
            assert d['i']==i and all(d[k]==v for k,v in expected.items())
        nextra+=1
    print('Verified supplementary streams',nextra)
    print('Verified orders, splits and RNG consumption for',n,'files. Native starts:',args.native)
    print('All 8 seeds: uniform coordinates differ by at most 2^-26, token grids agree at 2^-22.')


if __name__=='__main__':
    main()
