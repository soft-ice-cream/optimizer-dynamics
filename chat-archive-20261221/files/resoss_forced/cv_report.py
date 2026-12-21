from results import *
def summarize():
    rows=[]; theo=[]
    for path in sorted(OUT.glob('cv_*.npz')):
        key=path.stem[3:]
        task,r,phase=map(int,key.split('_'))
        with np.load(path)as e,np.load(OUT/f'bell_{key}.npz')as b:
            z=e['obs'];kt=e['k'];names=e['names']
            assert np.isfinite(z).all() and np.isfinite(kt).all() and z.shape==(10,2,128)
            label=dict(task=task,r=r,phase=phase)
            for name,v,k in zip(names,z,kt):
                rows.append(dict(**label,method=name,base=e['base'][1],train=v[0].mean(),test=v[1].mean(),
                       se=v[1].std(ddof=1)/np.sqrt(128),kmin=k.min(),kmax=k.max(),last=k[-1].mean()))
            g=float(b['unit_value']-b['open_value'])
            h=float(b['open_value']-b['causal_value'])
            assert np.isclose(g,np.sum(b['weight']*(b['open']-1)**2),atol=2e-6,rtol=1e-4)
            theo.append(dict(**label,train=e['base'][0],tuned=g,react=h,ctrl=(h+g)/e['base'][0],adaptive=h/e['base'][0]))
    d=pd.DataFrame(rows);a=pd.DataFrame(theo)
    assert len(d)==960
    write(d,'noise_controls');write(a,'value_estimates')
    means=d.groupby(['task','phase','method'])[['train','test','last','base']].mean().reset_index()
    write(means,'noise_means')
    for m in ('train','test'):
        print(means.pivot(index=['task','phase'],columns='method',values=m).round(6).to_string())
    print('projected open vs causal',a.groupby(['task','phase'])[['ctrl','adaptive']].mean().to_string())
    print('ranges',d.groupby('method').agg({'kmin':'min','kmax':'max'}).round(4).to_string())
    rows=[]
    for task,c in d.groupby('task'):
        T=c.pivot(index=['r','phase'],columns='method',values='test')
        TR=c.pivot(index=['r','phase'],columns='method',values='train')
        for other in ('unit','live','local','open','linear'):
            z=((T[other]-T.causal)/T[other]).groupby('r').mean()
            wins=int((z>0).sum());losses=int((z<0).sum())
            pv=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
            rows.append(dict(task=task,other=other,win=wins,lose=losses,p=pv,rel=z.mean(),
                         gain=(T[other]-T.causal).mean(),trainrel=((TR[other]-TR.causal)/TR[other]).mean()))
    stats=pd.DataFrame(rows).sort_values('p')
    stats['holm']=np.minimum(1.,np.maximum.accumulate(stats.p.to_numpy()*np.arange(15,0,-1)))
    print(stats.round(7).to_string(index=False))
    write(stats,'noise_tests')
if __name__=='__main__':summarize()
