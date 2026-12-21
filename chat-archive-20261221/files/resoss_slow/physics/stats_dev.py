"""Development progress for matched training blocks."""
from pathlib import Path
import numpy as np,json,csv
ROOT=Path(__file__).resolve().parents[1]
def summarize(save=False):
    rows=[json.loads(p.read_text()) for p in sorted((ROOT/'weights'/'control').glob('*.json'))]
    result=[]
    for arch,n in sorted(set((r['arch'],r['n']) for r in rows)):
        group=[r for r in rows if r['n']==n and r['arch']==arch]
        base={r['rep']:r for r in group if r['method']=='plain'}
        for method in sorted(set(r['method'] for r in group)):
            sub=[r for r in group if r['method']==method and r['rep'] in base]
            if not sub:continue
            dif=np.array([base[r['rep']]['dev']-r['dev'] for r in sub])
            item=dict(arch=arch,n=n,method=method,reps=len(sub),dev=float(np.mean([r['dev'] for r in sub])),
                gain=float(dif.mean()),wins=int((dif>0).sum()),best=np.mean([r['best'] for r in sub]),
                last=np.mean([r['last'] for r in sub]),secs=np.median([r['seconds'] for r in sub]))
            result.append(item)
    if save:
        for fname,a in [('control_dev',result),('control_runs',rows)]:
            with (ROOT/'results'/f'{fname}.csv').open('w',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
    return result
if __name__=='__main__':
    for row in summarize(True):
        print('{arch:>10} {n:4} {method:>10} {reps:2} dev {dev:.6f} diff {gain:+.6f} w {wins:2} last {last:.6f} sec {secs:.2f}'.format(**row))
