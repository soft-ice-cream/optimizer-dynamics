from trials import *
from scipy.stats import binom

def summarize():
    table=[];pairs=[];coverage=[];stress=[];slices=[]
    for name in PANELS:
        with np.load(OUT/f'{name}.npz') as f:d=dict(f)
        a=d['mse'].astype(float)
        # exact: stratify on all 36 fixed systems; resample 48 paired noises per system
        # other panels: resample all positions, schedules and noises of one parameter group as a unit.
        rng=np.random.default_rng(302947)
        if name=='exact':
            w=rng.multinomial(R,np.full(R,1/R),size=(3000,len(a))).astype(float).reshape(3000,-1)
            matrix=a.mean((1,2)).reshape(-1,len(KEYS))
            reject=d['reject']
            print('Rejection rate',reject.mean())
            assert not np.any(d['fail'][...,KEYS.index('ledger0')].astype(bool)&~reject)
        else:
            w=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=5000)
            matrix=a.mean((1,2,3))
        boot=w@matrix
        for j,model in enumerate(KEYS):
            m=a[...,j]
            row=dict(panel=name,method=model,beta=BETA[j],mse=m.mean(),end=d['end'][...,j].mean(),
                  worst_schedule=m.mean((0,1,3)).max(),worst_pos=m.mean((0,2,3)).max(),
                  gain=100*(1-m.mean()/a[...,0].mean()))
            for label in ('fail','conditional','worse','rarely','cost','excess'):
                row[label]=d[label][...,j].mean(dtype=float)
            table.append(row)
            for level,levels in [('pos',POS),('switch',['immediate','early','late','none'])]:
                for ii,label in enumerate(levels):
                    s=np.s_[:,ii,:,:] if level=='pos' else np.s_[:,:,ii,:]
                    slices.append(dict(panel=name,group=level,value=label,method=model,mse=m[s].mean(),
                        fail=d['fail'][...,j][s].mean(dtype=float),worse=d['worse'][...,j][s].mean(dtype=float)))
        for k,b in [('ledger0','point0'),('ledger02','point02'),('ledger0','open'),('ledger0','all0'),
                    ('ledger0','bank'),('bank','grid18'),('ledger0','enhanced'),('point0','hull')]:
            j,l=KEYS.index(k),KEYS.index(b)
            lo,hi=np.percentile(100*(1-boot[:,j]/boot[:,l]),[2.5,97.5])
            row=dict(panel=name,method=k,reference=b,gain=100*(1-a[...,j].mean()/a[...,l].mean()),
                     low=lo,high=hi)
            pairs.append(row)
            if k=='ledger0' and b in ['point0','open','bank']:print(name,b,[round(t,3) for t in (row['gain'],lo,hi)])
        for j,p in enumerate(POS):
            coverage.append(dict(panel=name,pos=p,
                       rejection=d['reject'][:,j].mean() if name=='exact' else '',
                       alive=d['size'][:,j,-1].mean(),move_rate=d['move'][:,j].mean()))
    for k,r in [('summary',table),('paired',pairs),('selection',coverage),('subgroups',slices)]:write(k,r)
    with np.load(OUT/'replication.npz') as f:
        rng=np.random.default_rng(84174)
        for k in ['point288_both_48','ledger288_both_48','ledger288_both_60','ledger288_actual_48']:
            first=f[k]
            b=f['base']
            joint=first[:,1:].max(1)
            ms=first[:,0]
            gains=[]
            for i in range(20):
                idx=rng.integers(0,len(b),size=(200,len(b)))
                gains.extend(100*(1-ms[idx].mean(1)/b[idx].mean(1)))
            from scipy.stats import binomtest
            ci=binomtest(int(joint.sum()),len(joint)).proportion_ci()
            row=dict(method=k,joint=joint.mean(),joint_low=ci.low,joint_high=ci.high,
                     gain=100*(1-ms.mean()/b.mean()),gain_low=np.percentile(gains,2.5),gain_high=np.percentile(gains,97.5))
            stress.append(row);print(row)
        rng=np.random.default_rng(11668)
        p=f['point288_both_48'][:,0]
        l=f['ledger288_both_48'][:,0]
        diffs=[]
        for i in range(50):
            idx=rng.integers(0,len(p),size=(100,len(p)))
            diffs.extend(100*(l[idx]-p[idx]).mean(1)/b[idx].mean(1))
        lo,hi=np.percentile(diffs,[2.5,97.5])
        write('replication_pair',[dict(first='point288',second='ledger288',
                 gain_gap_pp=100*(l-p).mean()/b.mean(),low_pp=lo,high_pp=hi)])
    write('replication_ci',stress)
if __name__=='__main__':summarize()
