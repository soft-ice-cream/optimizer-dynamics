"""Stage-6 integrity checks.  This verifier never edits phase1--phase5."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
from . import math_check
from .fit import records
from .runner import OUT

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); args=ap.parse_args()
    if not args.check: return
    math_check.tests()
    lock=OUT/'frozen_config.json'
    if not lock.exists(): raise SystemExit('missing frozen_config.json')
    cfg=json.loads(lock.read_text(encoding='utf-8'))
    rec=records(); h=hashlib.sha256()
    for p,_ in rec: h.update(p.name.encode()); h.update(p.read_bytes())
    if h.hexdigest()!=cfg['records_sha256']: raise SystemExit('calibration hash mismatch')
    test=list((OUT/'records'/'test').glob('*.json'))
    if test:
        seeds=sorted({json.loads(p.read_text())['seed'] for p in test})
        if seeds != list(range(7601,7609)): raise SystemExit(f'blind seeds incomplete: {seeds}')
    # Phase 5 is an immutable dependency.  Its verifier is called read-only.
    p5=OUT.parent/'phase5'/'verify.py'
    if p5.exists():
        r=subprocess.run([sys.executable,str(p5),'--check'],cwd=str(OUT.parent),capture_output=True,text=True)
        if r.returncode: raise SystemExit('phase5.verify --check failed\n'+r.stdout+'\n'+r.stderr)
    print('phase6.verify --check passed')

if __name__=='__main__': main()
