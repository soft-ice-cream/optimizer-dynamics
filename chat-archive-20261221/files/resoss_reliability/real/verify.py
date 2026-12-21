"""Read-only verification of aggregates from segment sums without any cache."""
from source import ROOT
import numpy as np,csv,json

with (ROOT/'segments.csv').open() as f:
    records=list(csv.DictReader(f))
stats=json.loads((ROOT/'metrics.json').read_text())
assert len(records)==264 and stats['max_prefix_change']<1e-10
for h in (32,128,256):
    result=stats['results'][str(h)]
    grouped=[]
    for trial in (1,10,11,12):
        rows=[r for r in records if int(r['trial'])==trial and int(r['h'])==h]
        assert len(rows)==22 and np.min(np.diff([int(r['start']) for r in rows]))>4096+256
        def total(k):return sum(float(r[k]) for r in rows)
        group=result['bytrial'][str(trial)]
        for k in group:
            np.testing.assert_allclose(group[k],total(k)/(len(rows) if k=='local_weight' else total('zero')))
        grouped.append(group)
    for k,value in result['mean'].items():
        np.testing.assert_allclose(np.mean([r[k] for r in grouped]),value)
print('OK: 4 held-out trials, 88 non-overlapping segments, 3 horizons, 8 predictors')
