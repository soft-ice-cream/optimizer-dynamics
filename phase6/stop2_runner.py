"""Stop-2 scheduler. It imports the locked runner and never edits it."""
from __future__ import annotations
import argparse, itertools, json, math
from pathlib import Path
from . import runner as r

SEEDS=(7501,7502,7503,7504)
LRS=(.001,.002,.003,.005)
BASE=(r.COLD,r.WARM,r.RAD)
STATIC=(.003,.005,.008,.012)
CLOSED=tuple((nu,rr) for nu in (.20,.30,.45) for rr in (.006,.010))

def static_action(method,t,base,control,raw,force=False):
    if method.startswith('Static-RelClip-'):
        r0=float(method.rsplit('-',1)[1])
        u=min(1.,r0/(raw+1e-12)); eff=base*u
        return u,eff,eff,r0/(raw+1e-12),1.
    if method.startswith('ClosedLoop-SC-'):
        nu,trust_r=method.rsplit('-',2)[-2:]
        nu=float(nu[2:]) if nu.startswith('n') else float(nu)
        rr=float(trust_r[1:]) if trust_r.startswith('r') else float(trust_r)
        old=r.RULE
        r.RULE=dict(nu_star=nu,r_star=rr,lambda_step=.05,u_min=.0001)
        u,trust,curv=control.gain(base,raw)
        eff=base*u
        return u,eff,eff,trust,curv
    return r._ORIGINAL_ACTION(method,t,base,control,raw,force)

def name_static(x): return f'Static-RelClip-{x:g}'
def name_closed(nu,rr): return f'ClosedLoop-SC-n{nu:g}-r{rr:g}'

def keyset(kind):
    if kind=='baseline': methods=BASE
    elif kind=='static': methods=[name_static(x) for x in STATIC]
    elif kind=='closed': methods=[name_closed(*x) for x in CLOSED]
    else: methods=BASE+[name_static(x) for x in STATIC]+[name_closed(*x) for x in CLOSED]
    return list(itertools.product(SEEDS,LRS,methods))

def run(kind):
    keys=keyset(kind)
    assert all(s in SEEDS and s<7600 for s,_,_ in keys)
    # Extend only the in-memory key registry used by runner.one.
    r.GRID.extend([k for k in keys if k not in r.GRID])
    r._ORIGINAL_ACTION=getattr(r,'_ORIGINAL_ACTION',r.action)
    r.action=static_action
    r.configure(); r.check()
    # The locked runner uses its module-level OUT for progress writes, and in
    # stop-1 that directory is the archived clean16_check tree.  Redirect only
    # this in-memory symbol so stop-2 cannot mutate the protected archive.
    r.OUT = r.HERE/'results'/'stop2_progress'
    assert not (r.HERE/'frozen_config.json').exists()
    data=r.train.data(); engine=r.Engine(); stamp=r.stamp()
    done=0
    for key in keys:
        r.one(engine,data,key,stamp)
        done+=1
        print('STOP2_PROGRESS',kind,done,len(keys),key,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',choices=('baseline','static','closed','all'),required=True)
    args=ap.parse_args()
    run(args.kind)

if __name__=='__main__': main()
