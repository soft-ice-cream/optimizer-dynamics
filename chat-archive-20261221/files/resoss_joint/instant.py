"""Post-hoc time step diagnostics on the frozen final study. No time step certificate."""
from broad import *
from analysis_joint import quant
def run():
    s=json.loads((OUT/'broad.json').read_text())
    rows=[]
    for i in [0,1]:
        rec,truth=draw(175083+i,12000,bool(i))
        blocks=[]
        for j in range(0,len(rec['pos']),128):
            k=slice(j,j+128)
            b,x=raw(rec['a'][k],rec['pre'][k],rec['pos'][k],['wide273'])
            u=directions(b,x[:,0],s['level'])
            blocks.append((b,u))
        b,u=map(np.vstack,zip(*blocks))
        with np.load(OUT/f'wide_test{i}.npz') as f:
            test=f['v']
        np.testing.assert_allclose(test[:,0],np.mean(u*u,axis=1),atol=1e-10)
        np.testing.assert_allclose(test[:,1],np.mean(u*(rec['y']-b),axis=1),atol=1e-10)
        d=u*s['gamma']
        active=d!=0
        mask=active.any(1)
        for label,y in [('observed',rec['y']),('clean',truth['clean'])]:
            diff=d*(d-2*(y-b))
            q=diff.mean(1)
            stats=np.column_stack([active.sum(1),(diff>0).sum(1),q,((y-b)**2).mean(1),
                (np.cumsum(diff,1).max(1)>1.e-12).astype(int)])
            np.savez_compressed(OUT/f'steps_{label}{i}.npz',v=stats)
            rows.append(dict(population=i,target=label,n=len(y),active=int(mask.sum()),points=int(active.sum()),
                point_errors=int((diff>0).sum()),rate_points=(diff[active]>0).mean(),
                any_prefix=stats[mask,4].mean(),errors=int((q>0).sum()),rate_active=(q[mask]>0).mean(),
                active_cvar=quant(q[mask],.01),gain_all=-100*q.mean()/stats[:,3].mean(),
                gain_active=-100*q[mask].mean()/stats[mask,3].mean()))
            print(i,label,*[round(float(v),5) for v in list(rows[-1].values())[3:]])
    write('time_metrics',rows)
if __name__=='__main__':run()
