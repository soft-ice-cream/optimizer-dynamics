"""Post-hoc precision control. Redo all Digits selections in NumPy float64.
Also isolate sensitivity to rounding just the initialization to float32.
The original FP32 primary results are left intact.
"""
from audit import *
def compute():
    all_rules={(i,j):(i,j) for i in range(10) for j in range(25)}
    rows=[]; checks=[]
    with (OUT/'audit.csv').open(encoding='utf8') as f:
        stored={(t['sampler'],int(t['split']),t['method']):t for t in csv.DictReader(f) if t['task']=='0'}
    for mode in ('rr','iid'):
        for r in range(500,520):
            with np.load(OUT/f'data_0_{r}.npz') as w:
                d=dict(w)
            val=[]
            for seed in (0,1):
                a=replay(d,0,mode,r,seed,all_rules)
                val.append(np.array([t[0] for t in a.values()]).reshape(10,25))
            picks=optimal(np.asarray(val))
            z=replay(d,0,mode,r,2,picks)
            for name,(i,j) in picks.items():
                old=stored[mode,r,name]
                old_pick=(int(old['grid_index']),int(old['readout_index']))
                rows.append(dict(sampler=mode,r=r,method=name,grid=i,readout=j,
                      changed=int(old_pick!=(i,j)),loss=z[name][0],metric=z[name][1],
                      fp32=float(old['test_loss'])))
            # Only the original flags enter this targeted check. No random seeds are altered.
            flags={name:(int(a['grid_index']),int(a['readout_index']))
                   for (m,rr,name),a in stored.items() if m==mode and rr==r and
                   max(abs(float(a[key]))for key in ('val0_delta','val1_delta','test_loss_delta'))>=1e-4}
            if flags:
                rounded=dict(d,s=d['s'].astype(np.float32).astype(np.float64))
                for s in range(3):
                    a=replay(d,0,mode,r,s,flags)
                    b=replay(rounded,0,mode,r,s,flags)
                    for name in flags:
                        checks.append(dict(sampler=mode,r=r,seed=s,method=name,
                                          base=a[name][0],round_init=b[name][0],
                                          delta=b[name][0]-a[name][0]))
            if r%5==4:print(mode,r,flush=True)
    for nm,z in [('reselect',rows),('perturb',checks)]:
        with (OUT/(nm+'.csv')).open('w',encoding='utf8',newline='')as f:
            out=csv.DictWriter(f,fieldnames=list(z[0]))
            out.writeheader()
            out.writerows(z)
if __name__=='__main__':compute()
