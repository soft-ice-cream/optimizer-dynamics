"""External comparator on the angular holdouts. Descriptive, added after the study."""
from orbit_delta import *
from markov_report import contrast,adjust
SHIFTS=(0.,.25,.5,1.)
def file_ext(k,r):return ROOT/'orbit_extra_scores'/f'delta_{k}_{r:02d}.npz'
def one(k,r):
    path=file_ext(k,r)
    if path.exists():return
    s=seed(k,r);d=DESIGNS[k];b=holdout(d,s)
    t=b['t'];u,ix,step=alternative(t,s)
    Y=b['end'];z=b['z']
    v=load(results(k,r))
    assert int(v['seed'])==s and np.array_equal(step,v['step']) and np.array_equal(ix,v['dimension'])
    assert np.max(abs(b['peak']-v['peak']))<1.e-8
    logs=[];checks=[];sec=[]
    for t0 in (t,u):
        start=time.perf_counter()
        ll=densities(z,t0,d,Y,step=.046,gains=SHIFTS)
        sec.append(time.perf_counter()-start)
        first=guarded(ll,Y)
        check=np.unique(np.r_[np.arange(64),b['peak'].max(1).argmax(),ll.min((1,2)).argmin(),
                        np.abs(ll[:,:,0]-ll[:,:,-1]).max(1).argmax()])
        ref=densities(z[check],t0[check],d,Y[check],step=.019,rad=11.,factor=2,gains=SHIFTS)
        err=abs(guarded(ref,Y[check])-first[check])
        logs.append(ll)
        checks.append(np.stack([err[:64].mean((0,1)),err[:64].max((0,1)),err.max((0,1))]))
    raw,alt=logs
    safe=guarded(raw,Y);q=guarded(alt,Y)
    B,A,E=binary(safe,q)
    def blocks(x):return x.reshape(64,-1,len(SHIFTS)).mean(1)
    dump(path,dict(seed=s,shifts=np.array(SHIFTS),ll=blocks(safe),raw=blocks(raw),binary=blocks(B),
                   acc=blocks(A),brier=blocks(E),elapsed=np.array(sec),check=np.stack(checks)))
def run(worker,total,start=0,stop=80):
    t0=time.perf_counter()
    for j,(k,r)in enumerate(CASES):
        if j%total==worker and start<=j<stop:
            one(k,r)
            print(j,k,r,time.perf_counter()-t0,flush=True)
def report():
    data=[];pairs=[];summary=[]
    keys=['anchor',tag(8192,MAIN),tag(8192,'joint'),tag(8192,'plain')]
    for k in 'ABCD':
        vals=[]
        for r in range(20):
            p=load(file_ext(k,r));q=load(results(k,r))
            assert int(p['seed'])==int(q['seed'])==seed(k,r)
            assert np.allclose(p['shifts'],np.array(SHIFTS))
            rows=[]
            for j,h in enumerate(SHIFTS):
                assert p['check'].shape==(2,3,len(SHIFTS))
                row=dict(group=k,rep=r,key=f'bridge{h}',elapsed=p['elapsed'].mean(),
                         mean_err=p['check'][:,0,j].mean(),max_err=p['check'][:,1,j].max(),worst=p['check'][:,2,j].max())
                for col in ('ll','binary','raw','acc','brier'):
                    y=p[col][:,j]
                    assert y.shape==(64,)and np.isfinite(y).all()
                    row[col]=y.mean()
                rows.append(row)
            for name in keys:
                j=list(q['keys']).index(name)
                row=dict(group=k,rep=r,key=name,elapsed=0.,mean_err=0.,max_err=0.,worst=0.)
                for col in ('ll','binary','raw','acc','brier'):
                    row[col]=q[col][:,j].mean()
                rows.append(row)
            data.extend(rows);vals.append(rows)
        names=[v['key']for v in vals[0]]
        v={key:{field:np.array([d[i][field]for d in vals]) for field in vals[0][0]if field not in ('group','rep','key')}for i,key in enumerate(names)}
        for name in names:
            row=dict(group=k,key=name,**{p:w.mean()for p,w in v[name].items()})
            row.update(worst_all=v[name]['worst'].max(),max_all=v[name]['max_err'].max(),
                       gain=(v[name]['ll']-v['anchor']['ll']).mean(),disc=(v[name]['binary']-v['anchor']['binary']).mean())
            print(k,name,*[round(row[v0],7)for v0 in ('gain','disc','acc','mean_err','worst_all','elapsed')])
            summary.append(row)
        for term in ('ll','binary'):
            for name in keys:
                for b0 in names[:len(SHIFTS)]:
                    pairs.append(dict(group=k,metric=term,first=name,second=b0,**contrast(v[name][term]-v[b0][term])))
    adjust(pairs)
    for w in pairs:
        w['both']=w['result']if w['result']==w['result_sign']else 0
    save('orbit_extra_means',summary);save('orbit_extra_runs',data);save('orbit_extra_comparison',pairs)
if __name__=='__main__':
    if len(sys.argv)==1:report()
    else:run(*map(int,sys.argv[1:]))
