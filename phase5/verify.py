"""Recreate phase 5 summaries without training, downloads or optional packages."""
import argparse
import csv
import difflib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (crosscheck, dense_check, figure, geometry, intervention, mechanical,
               mode_test, precision, predict, q_projection, recurrence, redraw, response, statistical)

HERE = Path(__file__).resolve().parent
DIRECTORIES = ('results','replication','diagnostic')


def inventory(root):
    panels,counts=redraw.records(root)
    dense=dense_check.verify(root/'dense')
    counts={name:len(records) for name,records in panels.items()} | {'dense':dense['files']}
    if any((root/'dense_cuda').glob('conditional-*.json')):
        backup=dense_check.verify(root/'dense_cuda',platform='cuda')
        counts['dense_cuda']=backup['files']
        p=dense_check.records(root/'dense')
        q=dense_check.records(root/'dense_cuda','cuda')
        for key in p.keys() & q.keys():
            assert all(p[key][k]==q[key][k] for k in dense_check.MARKS),key
    return counts


def suite():
    predict.self_test()
    statistical.tests()
    response.tests()
    recurrence.tests()
    mechanical.tests()
    geometry.tests()
    mode_test.tests()
    q_projection.tests()
    precision.tests()


def generate(root,dest,meta):
    assert meta['primary'] in ('cpu','cuda')
    counts=inventory(root)
    assert counts==meta['counts'],(counts,meta['counts'])
    incomplete=meta['provisional']
    if not incomplete:
        assert counts[meta['primary']]==32
    results={}
    for dev in ('cpu','cuda'):
        if not counts[dev]:
            continue
        out=dest/('results' if dev==meta['primary'] else 'replication')
        incomplete_dev=counts[dev]!=32 or incomplete
        if counts[dev]==32:
            assert (root/f'kernel-{dev}.json').exists()
        results[dev]=crosscheck.panel(root/dev,out,incomplete_dev)
        precision.analyze(root/dev,out,incomplete_dev)
        if not incomplete:
            figure.function_panel(results[dev],out)
            figure.loss_panel(results[dev],out)
    other=dest/'diagnostic'
    other.mkdir(exist_ok=True,parents=True)
    if len(results)==2 and results['cpu'].keys() & results['cuda'].keys():
        crosscheck.hardware(results,other)
    if counts['state']:
        intervention.analyze(root/'state',other,counts['state']!=16)
        q_projection.analyze(root/'state',other,counts['state']!=16)
    profile='dense_cuda' if counts['dense']<16 and counts.get('dense_cuda')==16 else 'dense'
    for src in ('dense','dense_cuda'):
        if not counts.get(src): continue
        folder=other if src==profile else dest/'replication'
        a=response.analyze(root/src,folder,counts[src]!=16)
        if not incomplete:
            figure.profile(a,folder)
        b=recurrence.analyze(root/src,folder,counts[src]!=16)
        mechanical.analyze(root/src,folder,counts[src]!=16)
        geometry.analyze(root/src,folder,a)
        mode_test.analyze(root/src,folder,counts[src]!=16)
        direct={(q['arm'],q['seed'],q['part'],q['step']):q for q in a if q['split']=='test'}
        for r in b:
            if r['step']=='all':
                continue
            d=direct[r['arm'],r['seed'],r['part'],r['step']]
            assert math.isclose(d['H_bv_cr'],r['H_lag'],abs_tol=2e-12,rel_tol=1e-8)
    print('Generated',counts,meta['primary'],'provisional',incomplete)
    return results


def match_csv(a,b):
    with a.open(encoding='utf8',newline='') as fa,b.open(encoding='utf8',newline='') as fb:
        n=0
        for i,(left,right) in enumerate(zip(csv.reader(fa),csv.reader(fb),strict=True)):
            for j,(x,y) in enumerate(zip(left,right,strict=True)):
                n+=1
                if x!=y:
                    assert math.isclose(float(x),float(y),abs_tol=1e-16,rel_tol=1e-10), (a.name,i,j,x,y)
        return n


def check(root,meta):
    with TemporaryDirectory() as tmp:
        test=Path(tmp)
        generate(root,test,meta)
        n=0
        def outputs(parent):
            return {x.relative_to(parent) for d in DIRECTORIES for x in (parent/d).glob('*')
                    if x.suffix in ('.csv','.md','.svg')}
        assert outputs(test)==outputs(root),outputs(test)^outputs(root)
        for rel in sorted(outputs(test)):
            a,b=root/rel,test/rel
            if a.suffix=='.csv':
                n+=match_csv(a,b)
            else:
                x,y=(z.read_text(encoding='utf8').splitlines() for z in (a,b))
                if x!=y:
                    lines=list(difflib.unified_diff(x,y,n=0))
                    raise AssertionError((str(rel),lines[:6]))
        print('Checked',len(outputs(test)),'summaries and',n,'CSV cells')


def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--write',choices=('cpu','cuda'))
    mode.add_argument('--tests',action='store_true')
    p.add_argument('--provisional',action='store_true')
    args=p.parse_args()
    suite()
    if args.tests:
        print('Formula, symmetry and synthetic tests passed')
        return
    f=HERE/'selection.json'
    if args.check:
        check(HERE,json.loads(f.read_bytes()))
    else:
        meta=dict(primary=args.write,provisional=args.provisional,counts=inventory(HERE))
        generate(HERE,HERE,meta)
        f.write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
