"""Analysis of independently refitted gates, with a second angle resolution."""
from gate_study import *
def controls(z,n):
    for q in PRIMARY:yield q,key(n,q)
def vectors(k,r):
    score=load(scorespath(k,r));w=load(modelpath(k,r));b=load(testpath(k,r))
    s=seed(k,r)
    assert int(score['seed'])==int(w['s'])==int(b['seed'])==s
    names,L=prediction(b['b'],w)
    assert names==list(score['keys']) and abs(L-score['raw']).max()<1.e-8
    assert abs(guarded(L,b['Y'])-score['ll']).max()<1.e-9
    assert L.shape==(HOLD,len(names)) and len(set(names))==len(names)
    assert np.isfinite(L).all() and np.isfinite(score['fine']).all()
    peak=score['peak']>4.
    assert peak.shape==(HOLD,)
    exp=[]
    for n in BUDGET:
        c,st=setup(n)
        for name,q,j in zip(TRIALS,c,st):
            v=w[key(n,name)]
            assert all(v[k0]==t0 for k0,t0 in q.__dict__.items())
            assert int(v['n'])==n and int(v['steps'])==j and int(v['seed'])==s+30000
            exp.append(float(v['export']))
    assert max(exp)<.001
    stats=[];a=score['ll'];f=score['fine']
    gap=a-a[:,:1]
    delta=f-f[:,:1]
    for i,name in enumerate(names):
        shift=abs(f[:,i]-a[:,i])
        stats.append(dict(group=k,r=r,seed=s,key=name,ll=a[:,i].mean(),fine=f[:,i].mean(),raw=L[:,i].mean(),
             gain=gap[:,i].mean(),gain_fine=delta[:,i].mean(),sat=peak.mean(),
             sat_gain=gap[peak,i].sum()/HOLD,other_gain=gap[~peak,i].sum()/HOLD,
             mesh=shift.mean(),meshmax=shift.max(),mesh99=np.quantile(shift,.99),
             above=(shift>.01).mean(),min=a[:,i].min(),elapsed=float(b['sec']),train_gen=float(w['gen']),
             export=max(exp)))
    return stats
def compare(v,q,n,name,group,second=None):
    first=key(n,MAIN)
    b=key(n,name)if second is None else second
    u=v[first];w=v[b]
    d={k:u[k]-w[k]for k in u}
    x=d['ll'];y=d['fine']
    q.append(dict(group=group,n=n,first=first,second=b,label=name,**contrast(x),
             fine=y.mean(),raw=d['raw'].mean(),sat=d['sat_gain'].mean(),other=d['other_gain'].mean(),
             fine_change=(y-x).mean(),fine_abs=abs(y-x).mean(),sign_flip=int(np.sign(x.mean())!=np.sign(y.mean()))))
def protect(q,name):
    adjust(q)
    for u in q:u['both']=u['result']if u['result']==u['result_sign']else 0
    save(name,q)
def report():
    runs=[];mean=[];specific=[];pooled=[];extras=[];sensitivity=[]
    seeds=set()
    for k,r in CASES:
        for offset in (0,10,1010,15000,30000):
            a=seed(k,r)+offset
            assert a not in seeds
            seeds.add(a)
        runs.extend(vectors(k,r))
    save('gateform_runs',runs)
    names=list(dict.fromkeys(u['key']for u in runs))
    M={}
    for k in GROUPS:
        v={}
        for name in names:
            q=[u for u in runs if u['key']==name and u['group']==k]
            assert [x['r']for x in q]==list(range(20))
            v[name]={f:np.array([u[f] for u in q])for f in q[0]if f not in ('group','key','r','seed')}
        M[k]=v
    M['all']={q:{f:np.mean([M[k][q][f]for k in GROUPS],axis=0)for f in M[GROUPS[0]][q]}for q in names}
    for k,v in M.items():
        for name,l in v.items():
            row=dict(group=k,key=name,**{p:q.mean()for p,q in l.items()})
            row['max_all']=max(l['meshmax'])if k!='all'else max(max(M[h][name]['meshmax'])for h in GROUPS)
            _,row['gain_low'],row['gain_high']=ci(l['gain'])
            mean.append(row)
        for n in BUDGET:
            for q,other in controls(v,n):
                compare(v,pooled if k=='all'else specific,n,q,k,other)
            for j in names:
                if j!=key(n,MAIN):compare(v,extras,n,j,k,j)
    assert len(specific)==7*39 and len(pooled)==39
    save('gateform_means',mean)
    protect(specific,'gateform_group')
    protect(pooled,'gateform_primary')
    # Extra contrasts are descriptive. Keep CIs and raw, unadjusted tests.
    save('gateform_descriptive',extras)
    for keys,q in [('all',pooled),('separate',specific)]:
        print(keys,{j:sum(u['both']==j for u in q)for j in (-1,0,1)})
    for name in PRIMARY:
        a=[u for u in pooled if u['label']==name]
        print(name,*[f"{1000*u['delta']:.4f}/{1000*u['fine']:.4f} ({u['both']:+d})"for u in a])
    for k,v in M.items():
        print(k,*[round(v[key(n,MAIN)]['gain'].mean()*1000,3)for n in BUDGET],
              'fine',*[round(v[key(n,MAIN)]['gain_fine'].mean()*1000,3)for n in BUDGET])
if __name__=='__main__':report()
