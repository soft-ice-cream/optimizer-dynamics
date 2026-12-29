"""Read-only inventory of protected files for the v3 experiment."""
import hashlib, json, csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'/'clean16_check'
INVENTORY=OUT/'protected.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(initialize=False):
    paths=[HERE/'analyze_first12.py',ROOT/'train.py',HERE/'PLAN_v3.md']
    for d in [ROOT/f'phase{i}' for i in range(1,6)]+[HERE/'results'/'first12']:
        paths.extend(p for p in d.rglob('*') if p.is_file())
    with (HERE/'results'/'first12'/'manifest.csv').open(encoding='utf-8-sig') as f:
        old=list(csv.DictReader(f))
    assert len(old)==12
    for row in old:
        p=HERE/'exploratory_first12'/row['file']
        assert p.parent==HERE/'exploratory_first12' and sha(p)==row['sha256']
        paths.append(p)
    digest={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    if initialize:
        OUT.mkdir(parents=True,exist_ok=True)
        with INVENTORY.open('x',encoding='utf8') as f:
            json.dump(digest,f,sort_keys=True,indent=2)
    assert digest==json.loads(INVENTORY.read_text(encoding='utf8'))
    print('Protected files verified:',len(digest),flush=True)
    return len(digest)

