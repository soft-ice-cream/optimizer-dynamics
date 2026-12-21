"""Inspect development results only, along with per-epoch learning curves, never new targets."""
from pathlib import Path
import json,numpy as np,csv
R=Path(__file__).resolve().parent
def scan():
    rows=[]
    for f in sorted((R/'weights').glob('*.json')):
        if f.name.endswith('ridge.json'):continue
        d=json.loads(f.read_text())
        label=f.stem.removesuffix('_'+str(d['seed']))
        rows.append(dict(label=label,**d))
    return rows
def summarize(write=False):
    rows=scan()
    groups=[]
    for name in sorted(set(r['label'] for r in rows)):
        rr=[v for v in rows if v['label']==name]
        x=np.array([r['dev'] for r in rr])
        groups.append(dict(label=name,n=len(x),dev=x.mean(),sd=x.std(ddof=1) if len(x)>1 else '',
                           params=rr[0]['params'],epochs=round(float(np.mean([r['best'] for r in rr])),1)))
    if write:
        for name,records in [('dev_runs',rows),('dev_models',groups)]:
            with (R/'results'/f'{name}.csv').open('w',newline='',encoding='utf8') as f:
                c=csv.DictWriter(f,fieldnames=records[0].keys());c.writeheader();c.writerows(records)
    return sorted(groups,key=lambda r:r['dev'])
if __name__=='__main__':
    for row in summarize(True):
        print('%18s %2d %.6f %7d %4.1f'%(row['label'],row['n'],row['dev'],row['params'],row['epochs']))
