"""Offline verification of stored scores and examples; no temporary work files."""
from data import OUT,ROOT,REGIMES,SIZES,generate
import csv,json
import numpy as np
from predict import predict

def rows(path):
    with path.open(encoding='utf8') as f: return list(csv.DictReader(f))

def verify():
    metrics=rows(OUT/'metrics.csv')
    paired=rows(OUT/'paired.csv')
    assert len(set(tuple(r[k] for k in ('split','band','condition','group','method','reference')) for r in paired))==len(paired)
    n=SIZES['test']
    nc=0
    worst=0.
    for b in (1,2):
        for s in ('test','fresh','stress'):
            with np.load(OUT/f'paired_{b}_{s}.npz') as f: rec=dict(f)
            L=rec['linked']
            masks={'all':L|~L,**{r:rec['regime']==j for j,r in enumerate(REGIMES)},
                   **{f'h{k}':rec['h']==k for k in (16,64,128)}}
            out={}
            for name,z in rec.items():
                if not name.startswith('pred_'):continue
                loss=(abs(z.T-rec['y'])**2).reshape(-1,len(L)).mean(0)
                br=(abs(z.T-rec['broken'])**2).reshape(-1,len(L)).mean(0)
                for cond,m in masks.items():
                    out[cond,name[5:]]=[loss[m].mean(),loss[m&L].mean(),loss[m&~L].mean(),br[m&L].mean()]
            for r in metrics:
                if r['split']==s and int(r['band'])==b:
                    vals=[float(r[k]) for k in ('mse','linked','independent','broken')]
                    np.testing.assert_allclose(out[r['condition'],r['method']],vals,atol=1.e-6,rtol=0)
                    nc+=1
            for r in paired:
                if r['split']==s and int(r['band'])==b:
                    j=['balanced','linked','independent','broken'].index(r['group'])
                    ratio=out[r['condition'],r['method']][j]/out[r['condition'],r['reference']][j]
                    assert abs(ratio-float(r['ratio']))<5.e-6
                    assert float(r['low_pct'])<=float(r['gain_pct'])<=float(r['high_pct'])
            if s=='fresh':
                for i,mode in enumerate(REGIMES):
                    d=generate(mode,b,'test',offset=36000)
                    target=rec['pred_safe_augmented'][n*i:n*i+12,0]
                    x,h=d['x'][:12],d['h'][:12]
                    x[np.arange(x.shape[1])>=512+h[:,None]]=np.nan
                    delta=abs(predict(x,h,b)-target).max()
                    assert delta<2.e-5
                    worst=max(worst,delta)
    assert nc==len(metrics)
    real=json.loads((ROOT/'real'/'screen.json').read_text())
    inst=rows(ROOT/'real'/'by_instrument.csv')
    assert len(inst)==25 and sum(int(r['notes']) for r in inst)==411
    for m,v in real['pooled']['mse'].items():
        assert abs(np.mean([float(r[m]) for r in inst])-v)<1.e-9
    print('OK',nc,'metric rows,',len(paired),'paired rows,',len(inst),'instruments, CPU max error',worst)
if __name__=='__main__': verify()
