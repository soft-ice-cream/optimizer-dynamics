"""Two-sided paired exact sign tests; Holm over the 12 planned comparisons."""
from report import np,pd,OUT,save
from scipy.stats import binomtest
def main():
    h=pd.concat([pd.read_csv(OUT/f'ctrl_{task}_{r}_{stage}.csv')for task in range(3)
        for r in range(100,112)for stage in (0,1)],ignore_index=True)
    assert len(h)==72*7 and np.isfinite(h.test).all()
    print('max residual',h.res.max())
    save(h,'control')
    means=h.groupby(['task','phase','method'])[['test','base','val','alpha','overlap']].mean().reset_index()
    save(means,'ctrl_means')
    print(means.pivot(index=['task','phase'],columns='method',values='test').round(6).to_string())
    print('mean projection overlap',means.pivot(index=['task','phase'],columns='method',values='overlap').round(3).to_string())
    rows=[]
    for (task,phase),q in h.groupby(['task','phase']):
        t=q.pivot(index='r',columns='method',values='test')
        for other in ['shared','curv']:
            diff=t[other]-t.joint
            wins=int(sum(diff>0));losses=int(sum(diff<0))
            p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
            rows.append(dict(task=task,phase=phase,other=other,wins=wins,losses=losses,p=p,
                             change=diff.mean(),rel=diff.mean()/t[other].mean(),median=diff.median()))
    s=pd.DataFrame(rows).sort_values('p')
    s['holm']=(s.p*np.arange(len(rows),0,-1)).clip(upper=1).cummax()
    print(s.round(7).to_string(index=False))
    save(s,'ctrl_tests')
    print('selected grid limits',h[(h.alpha<=2**-10)|(h.alpha>=4)].groupby(['task','phase','method']).size())
    print('shared beta',h[h.method=='shared'].groupby(['task','phase','bout']).size())
    pairs=pd.read_csv(OUT/'sparse.csv')
    cond=pairs[['energy','near','random','drive','both']].div(pairs.full,axis=0)-1
    save(cond.groupby(pairs.task).mean().reset_index(),'sparse_errors')
if __name__=='__main__':main()
