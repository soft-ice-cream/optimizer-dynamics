from physics import *
from compare import write
from scipy.special import expit
from mismatch import evaluate
import csv

def main():
    tables=[];comparisons=[];systems=[];seed_rows=[]
    scores={}
    records=list(csv.DictReader((OUT/'systems.csv').open()))
    for part,J,n in [('test',12,128),('same',1,512)]:
        rseed=[r for r in records if r['split']==part]
        assert len(rseed)==J
        with np.load(WORK/f'dr_{part}.npz') as f:
            Y=f['y']
            base=((f['physical']-Y[:,:,None])**2).mean(1)
        vals={k:base[:,i].reshape(J,6,2,n) for i,k in enumerate(['open','independent','mix50'])}
        for k in ('raw','candidate','evidence'):
            l=[]
            for s in (273,419,991):
                with np.load(OUT/f'loss_{k}_{s}.npz') as f:l.append(f[part].reshape(J,6,2,n))
                seed_rows.append(dict(split=part,method=k,seed=s,mse=l[-1].mean()))
            vals[k]=np.mean(l,axis=0)
        for k in ('grid','true_parameters'):vals[k]=np.empty((J,6,2,n))
        for j,r in enumerate(rseed):
            spec=tuple(float(r[k]) for k in ('f1','f2','rho','sa','sr'))
            dr=drivers(int(r['seed']),n,spec)
            for i,pos in enumerate(POS):
                x=observations(dr,pos)
                l=evaluate(x,pos,spec)
                np.testing.assert_allclose(l['nominal'],vals['mix50'][j,i],atol=2e-6,rtol=1e-6)
                for k in ('grid','true_parameters'): vals[k][j,i]=l[k]
        for k,v in vals.items():
            scores[f'{part}_{k}']=v.astype('f')
            for j in range(J):systems.append(dict(split=part,index=j,method=k,mse=v[j].mean()))
            for p in range(7):
                m=v if p==6 else v[:,p:p+1]
                tables.append(dict(split=part,pos=POS[p] if p<6 else 'all',method=k,
                            mse=m.mean(),stay=m[:,:,0].mean(),flip=m[:,:,1].mean()))
        nboot=J if J>1 else n
        w=np.random.default_rng(7291).multinomial(nboot,np.full(nboot,1/nboot),size=5000)
        for method,ref in [('candidate','raw'),('evidence','raw'),('evidence','candidate'),
                           ('evidence','mix50'),('evidence','grid'),('evidence','independent'),
                           ('candidate','mix50'),('candidate','grid'),('raw','mix50')]:
            a,b=[vals[k].mean(axis=(1,2,3) if J>1 else (0,1,2),dtype=np.float64) for k in (method,ref)]
            ratio=100*(1-a.mean()/b.mean())
            low,high=np.percentile(100*(1-(w@a)/(w@b)),[2.5,97.5])
            comparisons.append(dict(split=part,method=method,reference=ref,gain=ratio,
                                    low=low,high=high,wins=int((a<b).sum()),units=nboot))
        print(part,{k:round(float(v.mean()),5) for k,v in vals.items()},flush=True)
    for k,r in [('transfer',tables),('transfer_pairs',comparisons),('transfer_by_system',systems),
                ('transfer_seeds',seed_rows)]:write(k,r)
    np.savez_compressed(OUT/'transfer_losses.npz',**scores)
if __name__=='__main__': main()
