"""Post-hoc matched-input diagnostic after viewing wavebase_a_main.
No parameter fits, new labels, endpoint-dependent gates, or random candidate draws.
"""
from wavebase_report import w,np,f,compare,tests,SIZES,KINDS

def networks():
    result={}
    for n in SIZES:
        for tag in ('field','real'):
            for j in range(5):
                u=w.load(w.teach_path(tag,n,j))
                assert int(u['seed'])==4131000000+j*1000 and int(u['n'])==n
                assert str(u['tag'])==tag and int(u['dims'])==25 and float(u['power'])==.2
                result[n,tag,j]=u
    return result

def replay():
    b=f.models()
    nets=networks()
    trees=[(n,'tree',-1)for n in SIZES]
    groups=trees+list(nets.keys())
    metrics=('density','posterior')
    arows={(r['group'],int(r['r']),r['name']):r for r in w.table('wavebase_a_runs')}
    data=np.zeros((len(w.A_KEYS),20,len(KINDS),len(groups),len(metrics)))
    rows=[]
    for g,k in enumerate(w.A_KEYS):
        for r in range(20):
            a=w.load(w.wave_path(k,r))
            pos=w.wcvalues(a)
            s=w.new_seed(k,r)
            assert int(a['seed'])==s and np.array_equal(pos,np.random.default_rng(s+2).integers(2,size=512))
            cols=[]
            for col in range(2):
                X=a['X'][:,col]
                slow=w.inputs({'X':X},'slow')
                assert np.array_equal(slow,w.teach_inputs({'X':X},'field'))
                parts=[]
                for n in SIZES:
                    name='field_slow_'+str(n)
                    u=b[name]
                    assert float(u['power'])==.2
                    parts.append(f.choose(X,None,name,u))
                parts+= [w.teach_assign(slow,u) for u in nets.values()]
                cols.append(np.stack(parts))
            j=np.stack(cols,axis=2)
            assert j.shape==(len(groups),512,2) and np.all(w.LEVELS[j].sum(1)==10752)
            for h,kind in enumerate(KINDS):
                scores=a['ref']+a['err'][np.arange(512)[:,None],np.arange(2)[None,:],w.SPLITS.index(kind),j]
                result=w.row_metrics(np.concatenate((a['ref'][None],scores)),pos)
                for i,(n,tag,seed) in enumerate(groups):
                    q={m:result[m][1+i].mean()for m in metrics}
                    if tag=='tree':
                        truth=arows[k,r,'field_slow_'+str(n)+'_'+kind]
                        assert max(abs(q[m]-float(truth[m]))for m in metrics)<1.e-14
                    rows.append(dict(group=k,r=r,n=n,method=tag,init=seed,kind=kind,**q))
                    data[g,r,h,i]=list(q.values())
        print('checked matched',k,flush=True)
    assert np.isfinite(data).all() and len(rows)==100*2*22
    z=[]
    avgs=[]
    for cohort in ['main']+w.A_KEYS:
        indices=np.arange(4)if cohort=='main'else [w.A_KEYS.index(cohort)]
        d=data[indices].mean(axis=0)
        for n in SIZES:
            for h,kind in enumerate(KINDS):
                for m,key in enumerate(metrics):
                    v={}
                    for t in ('tree','field','real'):
                        codes=[i for i,q in enumerate(groups)if q[:2]==(n,t)]
                        assert len(codes)==(1 if t=='tree'else 5)
                        values=d[:,h,:,m][:,codes]
                        v[t]=values.mean(1)
                        avgs.append(dict(group=cohort,n=n,kind=kind,metric=key,method=t,
                                         mean=v[t].mean(),best_init=values.mean(0).min(),
                                         worst_init=values.mean(0).max()))
                    if cohort in ('main','A5'):
                        for t,u in [('tree','field'),('field','real')]:
                            tag=lambda a:('field_slow_'if a=='tree'else 'mlp_'+a+'_')+str(n)
                            z.append(compare(cohort,kind,key,tag(t),tag(u),v[t],v[u]))
    assert len(z)==32 and len(avgs)==144
    tests(z,'a_matched')
    w.save('wavebase_a_matched_means',avgs)
    w.save('wavebase_a_matched_runs',rows)
if __name__=='__main__':
    replay()
