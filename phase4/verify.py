"""Reproduce the registered outputs with only the Python standard library.

python -B -m phase4.verify --check
python -B -m phase4.verify --write
"""
import argparse
import csv
from pathlib import Path
import json
import math
import tempfile
from phase4 import audit, compare, frequency, identity, stats, transfer, figure, more, predict, outside

ROOT=Path(__file__).resolve().parent
TOLERANCE=1.e-9


def tests():
    stats.tests()
    identity.self_test()
    frequency.tests()
    transfer.tests()
    more.tests()
    predict.tests()
    assert stats.TAU==audit.TAU
    assert len(audit.PANEL)==16 and set(audit.PANEL)==set(identity.PANEL)


def same(x,y,name):
    if x==y:
        return
    if not math.isclose(float(x),float(y),rel_tol=TOLERANCE,abs_tol=5.e-16):
        raise ValueError((name,x,y))


def match(generated,original):
    if generated.read_bytes()==original.read_bytes():
        return
    if original.suffix!='.csv':
        raise ValueError('nonidentical file '+str(generated))
    def read(path):
        with path.open(encoding='utf8',newline='') as f:
            return list(csv.reader(f))
    for i,(a,b) in enumerate(zip(read(generated),read(original),strict=True)):
        for j,(x,y) in enumerate(zip(a,b,strict=True)):
            same(x,y,(generated.name,i,j))
    print('Numerically matched',generated.name)


def bykey(rows):
    lookup={(r['arm'],r['seed']):r for r in rows}
    assert len(lookup)==len(rows)
    return lookup


def panel(source,out,partial=False):
    jobs,rows=audit.load_panel(source,partial=partial)
    assert all(d['backend']==source.name for d in jobs.values())
    if not rows:
        return jobs
    out.mkdir(exist_ok=True,parents=True)
    audit.dump(out/'audit.csv',rows)
    detailed=bykey(stats.process(source,out,partial=partial))
    orth=bykey(identity.process(source,out,partial=partial))
    symmetry=bykey(transfer.process(jobs,out))
    frequency.process(rows,out)
    predict.work(jobs,out)
    outside.process(jobs,orth,out)
    if len(rows)==16:
        figure.evidence(rows,out)
        figure.losses(list(symmetry.values()),out)
    assert set(jobs)==set(detailed)==set(orth)==set(symmetry)
    for a in rows:
        key=a['arm'],a['seed']
        d,o,z=detailed[key],orth[key],symmetry[key]
        for k in ('J','J12','J34','Z','R_q','D','X','Y'):
            same(a[k],d[k],(key,k))
        for k in a:
            if k.startswith(('ce_','linear_','mae_','resid_','diff_')):
                same(a[k],d[k],(key,k))
        same(a['J'],o['J'],key)
        same(d['J_q'],o['J_total'],key)
        same(a['linear_full_all'],o['first_G2_full_all'],key)
        same(z['gain_all'],o['G2_full_all'],key)
        for k in ('U1','U4'):
            same(z[k],d[k],(key,k))
    print(source.name, len(rows),'cross-checked with independent formulas')
    return jobs


def generate(meta,out):
    which=meta.get('primary')
    main=which or 'cuda'
    other='cpu' if main=='cuda' else 'cuda'
    assert main in ('cpu','cuda')
    groups={}
    for tag,dest in [(main,'results'),(other,'replication')]:
        groups[tag]=panel(ROOT/tag,out/dest,partial=tag!=which)
        if meta:
            assert len(groups[tag])==meta[tag]
    actual=compare.crossed(groups['cpu'],ROOT/'cross',out/'replication')
    refs,supplement=more.process(groups['cpu'],ROOT/'extra',out/'replication')
    hardware=compare.across(groups['cpu'],groups['cuda'],out/'replication')
    if meta:
        if which:
            assert meta[which]==16
        else:
            assert max(meta['cpu'],meta['cuda'])<16, 'unassigned complete panel'
        assert len(hardware)==len(set(groups['cpu']) & set(groups['cuda']))
        if which:
            assert len(hardware)==min(meta['cpu'],meta['cuda'])
        assert len(list((ROOT/'cross').glob('joint-*.json')))==meta['cross']
        assert len(actual)==meta['matched']
        assert len(refs)==meta['extra'] and len(supplement)==meta['six']
    print('new futures',len(refs),'paired supplement',len(supplement))
    print('crossed',len(actual),'platform pairs',len(hardware),'primary',which)


def verify(check=True):
    tests()
    selection=ROOT/'selection.json'
    if not selection.is_file():
        assert check,'select the platform first'
        with tempfile.TemporaryDirectory() as t:
            generate({},Path(t))
        print('Partial audit only')
        return
    meta=json.loads(selection.read_text(encoding='utf8'))
    assert meta['primary'] in ('cpu','cuda',None)
    with tempfile.TemporaryDirectory() as t:
        target=Path(t) if check else ROOT
        generate(meta,target)
        if check:
            for folder in ('results','replication'):
                wanted={p.name for p in (target/folder).glob('*') if p.is_file()}
                recorded={p.name for p in (ROOT/folder).glob('*') if p.is_file()}
                assert wanted==recorded,(folder,wanted^recorded)
                for name in sorted(wanted):
                    match(target/folder/name,ROOT/folder/name)
    print('Complete panel' if meta['primary'] else 'Unselected partial snapshot', 'verified' if check else 'written')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--write',action='store_true')
    verify(parser.parse_args().check)
