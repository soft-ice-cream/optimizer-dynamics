"""Report schedule contrasts and verify initial pairing using the recorded traces."""
from analyze import load,episodes,np
import csv
import sys

def summary(screen='screen.jsonl',schedule='schedules.jsonl',out='recalculated.csv'):
    main = load(screen)
    extra = load(schedule,9)
    assert set(main).isdisjoint(extra)
    runs = {**main,**extra}
    seeds = (2101,2102,2103)
    for seed in seeds:
        for w in (0,1):
            np.testing.assert_allclose(main[seed,.90,w][0][:2],main[seed,.95,w][0][:2],rtol=2e-5,atol=1e-5)
        print(seed,"cold - warm, loss on the second batch",main[seed,.9,0][0][1,0]-main[seed,.9,1][0][1,0])
    rows = []
    for b,w in [(.90,i) for i in range(5)]+[(.95,0),(.95,1)]:
        values,events = [],0
        for seed in seeds:
            a,v = runs[seed,b,w]
            np.testing.assert_allclose(a[0],runs[seed,.9,0][0][0],rtol=2e-5,atol=1e-5)
            values.append(v)
            events += len(episodes(a[:,0])[1])
        val = np.array(values)
        ref = np.stack([runs[s,b,1][1] for s in seeds])
        delta = val-ref
        print(b,w,"means",val.mean(0)[[0,2]],"paired vs full ramp",delta[:,2,:],"sustained",events)
        rows.append(dict(beta1=b,schedule=w,ce1=val[:,0,0].mean(),acc1=val[:,0,1].mean(),
                         ce3=val[:,2,0].mean(),acc3=val[:,2,1].mean(),
                         delta_ce3=delta[:,2,0].mean(),delta_acc3_pp=100*delta[:,2,1].mean(),events=events))
    if out:
        with open(out,"w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

if __name__=='__main__':
    summary()
