"""Average all subsets of the saved paths. The replicate unit stays the starting state."""
from itertools import combinations
from report import OUT, pd, np, read, write, paired, logsumexp

def main():
    records=[]
    for exp,prefix in [('fixed','cifar'),('tuned','cifar'),('boundary','boundary')]:
        ds=read(('boundary'if prefix=='boundary' else 'pilot')+'_diffs')
        for r in range(2,8):
            with np.load(OUT/f'{prefix}_{r}.npz')as d:
                target=d['y']
                vals=[]
                for mode in ('rr','iid'):
                    key=[k for k in d.files if k.startswith(mode+'_') and (exp=='boundary' or (k.endswith('_0.01')==(exp=='fixed')))]
                    assert len(key)==1
                    lp=d[key[0]].astype(float)
                    truth=lp[:,np.arange(len(target)),target]
                    vals.append(np.array([np.mean([-np.mean(logsumexp(truth[list(ix)],axis=0)-np.log(k))
                                             for ix in combinations(range(4),k)])for k in range(1,5)]))
                for k,(u,v) in enumerate(zip(*vals),1):
                    if k in (1,4):
                        metric='risk'if k==1 else 'mix'
                        row=ds[(ds.setting==exp)&(ds.r==r)&(ds.metric==metric)].iloc[0]
                        assert abs(u-row.rr)<1.e-7 and abs(v-row.iid)<1.e-7
                    records.append(dict(setting=exp,r=r,k=k,rr=u,iid=v,diff=u-v))
    d=pd.DataFrame(records)
    write(d,'pool_by_start')
    tab=pd.DataFrame([dict(setting=s,k=k,rr=g.rr.mean(),iid=g.iid.mean(),**paired(g['diff']))
                      for (s,k),g in d.groupby(['setting','k'])])
    write(tab,'pool_summary')
    print(tab[['setting','k','rr','iid','delta','lo','hi','neg']].to_string(index=False))
if __name__=='__main__':main()
