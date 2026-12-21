"""Offline verification using class labels, within-task score ranks and held-out inputs."""
from probe import ROOT, TESTS, GROUPS, TIMES, OBS, VISIBLE, key, score, check, np, csv, rankdata

def verify_table(row,y,s):
    assert len(y)==int(row['n']) and y.sum()==int(row['positive'])
    assert (~y).sum()==int(row['negative'])
    # Midrank decomposition of the Mann-Whitney statistic and paired DeLong covariance.
    z=s.astype(float)/2
    np.testing.assert_array_equal(z,rankdata(z,axis=0))
    p=z[y];q=z[~y]
    u=(p-rankdata(p,axis=0))/len(q)
    v=1-(q-rankdata(q,axis=0))/len(p)
    np.testing.assert_allclose(u.mean(0),v.mean(0),atol=1e-10)
    means=(p.sum(0)-len(p)*(len(p)+1)/2)/(len(p)*len(q))
    cov=np.cov(u,rowvar=False)/len(u)+np.cov(v,rowvar=False)/len(v)
    for j,k in enumerate((*OBS,'dual_minus_single','dual_minus_dup')):
        c=np.zeros(3)
        if j<3:c[j]=1
        else:c[2],c[j-3]=1,-1
        val=c@means
        err=1.95996398454*np.sqrt(max(c@cov@c,0.))
        interval=[val,max(0. if j<3 else -1.,val-err),min(1.,val+err)]
        np.testing.assert_allclose([float(row[k+s]) for s in ('','_lo','_hi')],interval,atol=1e-9,rtol=0)

def run():
    check()
    with (ROOT/'aucs.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    table={(r['split'],r['task'],float(r['pos']),int(r['prefix'])):r for r in rows}
    with np.load(ROOT/'weights.npz') as f:w=dict(f)
    with np.load(ROOT/'examples.npz') as f:e=dict(f)
    with np.load(ROOT/'ranks.npz') as f:ranks=dict(f)
    assert len(w)==120 and len(table)==len(rows)==144
    calls=0
    for name in TESTS:
        for task,positions in GROUPS.items():
            for p in positions:
                if p and name.startswith('node'):continue
                k=name+'_'+key(task,p)
                x={obs:e[k+'_'+obs] for obs in VISIBLE}
                for i,t in enumerate(TIMES):
                    y=ranks[k+'_label'][:,i]
                    s=ranks[f'{k}_{t}']
                    verify_table(table[name,task,p,t],y,s)
                    ref=e[k+'_scores'][:,i,:]
                    np.testing.assert_array_equal(rankdata(s[:4],axis=0),rankdata(ref,axis=0))
                    for j,o in enumerate(OBS):
                        inputs={c:a.copy() for c,a in x.items()}
                        inputs['a'][:,96+t:]=np.nan
                        inputs['w'][:,t if o=='dual' else 0:]=np.nan
                        inputs['dup'][:,t if o=='dup' else 0:]=np.nan
                        got=score(inputs,t,o,w,task,p)
                        np.testing.assert_allclose(got,ref[:,j],atol=1e-5,rtol=1e-6)
                        calls+=1
    print('PASS',len(table),'paired AUC rows, rank covariance and',calls,'prefix and input isolation checks')

if __name__=='__main__':run()
