"""Recompute all published results from per-seed files. Standard library, no training."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from phase3 import figure, report, replicate, sensitivity
from phase3.audit import audit, require

ROOT = Path(__file__).resolve().parent


def tests():
    assert len(report.bootstrap_counts(8)) == 6435
    assert report.resample_interval([2., 2., 2.]) == (2., 2.)
    pairs = [dict(seed=i, eval=dict(base=dict(ce=2.+(.5 if i else -1.)), full=dict(ce=2.)))
             for i in range(8)]
    c = report.compare('W', pairs, 'base')
    assert c['sign_p'] == .0703125 and c['screen']=='pass' and c['wins']==7
    pairs[0]['eval']['base']['ce']=-2.
    c=report.compare('R', pairs, 'base')
    assert c['screen']=='fail' and c['wins']==7
    pairs[0]['eval']['base']['ce']=2.
    assert report.compare('R', pairs, 'base')['ties']==1
    for k in (0.,.1,.25,.5,.75,1.):
        u=2*k-1
        beta=math.fsum(math.comb(9,i)*k**i*(1-k)**(9-i) for i in range(5,10))
        ref=.5+315/256*(u-4*u**3/3+6*u**5/5-4*u**7/7+u**9/9)
        assert abs(beta-ref)<1e-12


def match(path, reference):
    if path.read_bytes()==reference.read_bytes():
        return
    # Floating point reductions can vary at the last bits across libm versions.
    if path.suffix != '.csv':
        raise AssertionError(f'{path.name} differs')
    def read(p):
        with p.open(encoding='utf8',newline='') as f:
            return list(csv.DictReader(f))
    new, old=read(path),read(reference)
    for a,b in zip(new,old,strict=True):
        require(a.keys()==b.keys(),'fields')
        for k in a:
            if a[k]!=b[k]:
                require(math.isclose(float(a[k]),float(b[k]),rel_tol=1e-9,abs_tol=1e-13),
                        f'{path.name} {k} {a[k]} vs {b[k]}')
    print(path.name, 'numerically matched')


def verify(check):
    tests()
    control=ROOT/'selection.json'
    if not control.exists():
        # While the jobs are still running, exercise the full reader on the available files.
        require(check,'no primary backend selected yet')
        with tempfile.TemporaryDirectory() as tmp:
            report.process(ROOT/'cuda', Path(tmp), partial=True)
            if (ROOT/'cpu').exists():
                replicate.process(ROOT/'cpu',ROOT/'cuda',Path(tmp)/'hardware.csv')
        print('Intermediate checks only. No final panel selected.')
        return
    config=json.loads(control.read_text(encoding='utf8'))
    main=config['primary']
    require(main in ('cpu','cuda') and config[main]==18,'a complete single backend is required')
    other='cpu' if main=='cuda' else 'cuda'
    for label in (main,other):
        files=list((ROOT/label).glob('choose-*.json'))
        require(len(files)==config[label],f'wrong {label} count')
        if files:
            jobs, sources=report.load_panel(ROOT/label, partial=label!=main)
            require(len(jobs)==len(files)==len(sources) and all(s['backend']==label for s in sources), 'panel mismatch')
            require(all(audit(j)['geom'] < 1e-10 for j in jobs), 'bad geometry')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp) if check else ROOT
        report.process(ROOT/main, out/'results')
        sensitivity.inspect(report.load_panel(ROOT/main)[0], out/'results')
        figure.render(out/'results')
        ET.parse(out/'results'/'differences.svg')
        if config[other]:
            report.process(ROOT/other, out/'replication', partial=(config[other]<18))
            sensitivity.inspect(report.load_panel(ROOT/other, partial=True)[0], out/'replication')
            replicate.process(ROOT/'cpu', ROOT/'cuda', out/'replication'/'hardware.csv')
        if check:
            for p in sorted(out.rglob('*')):
                if p.is_file():
                    match(p, ROOT/p.relative_to(out))
    print('Primary',main,'verified' if check else 'written',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    cmd=parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument('--check',action='store_true')
    cmd.add_argument('--write',action='store_true')
    verify(parser.parse_args().check)
