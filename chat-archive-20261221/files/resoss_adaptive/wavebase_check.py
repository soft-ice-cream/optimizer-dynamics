"""Rebuild response plans from visible conditions and audit fixed held-out schedules."""
import time
from wavebase_report import freeze, f, w, np
from wave_serve import ResponseTable, log_density, prepare_table

SERVICE=('slow','peak','field_slow_12288','field_spectrum_12288','geom')

def prepare(z,t,d,policy,models,reference):
    if policy not in f.POLICIES:
        return prepare_table(z,t,d,policy,reference)
    x=w.slow_features(z,t,d)[2]
    mix=w.physics_prior(x)
    p=w.categories(d)[0][80:241]
    assert len(p)==161
    seen=policy=='geom' or f.NAMES[policy][1]=='spectrum'
    used=0
    c=None
    if seen:
        base=w.encode_many(z,t,d,p[::16])
        c=w.difficult(base,p[::16],d)
        used=11*512
    j=f.choose(x,c,policy,models[policy])
    n=w.LEVELS[j]
    blocks=[]
    for level in w.LEVELS:
        ids=np.flatnonzero(n==level)
        if ids.size==0:continue
        angles=p[::160//(level-1)]
        assert len(angles)==level
        if seen:
            mask=np.isin(angles,p[::16])
            assert mask.sum()==11 and np.array_equal(angles[mask],p[::16])
            field=np.empty((ids.size,level,38))
            field[:,mask]=base[ids]
            if (~mask).any():
                field[:,~mask]=w.encode_many(z[ids],t[ids],d,angles[~mask])
            used+=ids.size*int((~mask).sum())
        else:
            field=w.encode_many(z[ids],t[ids],d,angles)
            used+=ids.size*level
        blocks.append((ids,field))
    assert used==n.sum()==10752
    return ResponseTable(d,policy,n,used,mix,blocks)

def replay():
    b,refs=freeze()
    par=w.parameters()
    counts={(row['group'],int(row['r']),row['name']):np.array([int(row[f'M{i}'])for i in w.LEVELS])
            for row in w.table('wavebase_a_counts')}
    rng=np.random.default_rng(4239000001)
    rows=[]
    # Warm all timing paths on a development input, with an arbitrary endpoint for the score.
    k='I'
    d=w.DESIGN[k]
    a=w.bundle(k,4)
    z=w.unstack(a['X'][:,12:16])
    t=a['X'][:,16:18]
    for policy in SERVICE:
        plan=prepare(z,t,d,policy,b,refs)
        for method in ('kernel','local'):
            log_density(plan,np.zeros((512,4)),method,par)
    for group in w.A_KEYS:
        record=w.load(w.wave_path(group,0))
        d=w.FINAL_DESIGN[group]
        seed=w.new_seed(group,0)
        z,t=w.conditions(512,seed)
        u,_,_=w.alternative(t,seed)
        pos=np.random.default_rng(seed+2).integers(2,size=512)
        assert np.array_equal(pos,record['position'])
        actual={policy:np.zeros(5,dtype=int) for policy in SERVICE}
        for c in range(2):
            a=np.where((pos==c)[:,None],t,u)
            X=record['X'][:,c]
            assert np.array_equal(X[:,12:16],w.stack(z)) and np.array_equal(a,X[:,16:18])
            for order,p in enumerate(rng.permutation(SERVICE)):
                policy=str(p)
                start=time.perf_counter()
                plan=prepare(z,a,d,policy,b,refs)
                mid=time.perf_counter()
                kernel=log_density(plan,record['Y'],'kernel',par)
                end=time.perf_counter()
                local=log_density(plan,record['Y'],'local',par)
                J=np.searchsorted(w.LEVELS,plan.assignment)
                assert plan.solves==10752 and np.array_equal(w.LEVELS[J],plan.assignment)
                actual[policy]+=np.bincount(J,minlength=5)
                expected=f.choose(X,record['C'][:,c],policy,b[policy]) if policy in f.POLICIES else w.schedule(X,record['C'][:,c],policy,refs)
                assert np.array_equal(J,expected)
                error={}
                for method,e in [('local',local),('kernel',kernel)]:
                    truth=record['ref'][:,c]+record['err'][np.arange(512),c,w.SPLITS.index(method),J]
                    error[method]=float(np.max(abs(e-truth)))
                    assert error[method]<1.e-7
                rows.append(dict(group=group,r=0,col=c,order=order,name=policy,solves=plan.solves,
                                 build_ms=1000*(mid-start)/512,score_ms=1000*(end-mid)/512,
                                 total_ms=1000*(end-start)/512,**error))
        for policy in SERVICE:
            assert np.array_equal(actual[policy],counts[group,0,policy])
        print('replayed',group,flush=True)
    assert len(rows)==50
    w.save('wavebase_replay',rows)
    print('max discrepancy',max(max(r['kernel'],r['local'])for r in rows))
    for policy in SERVICE:
        data=[r['total_ms']for r in rows if r['name']==policy and r['group']!='A5']
        print(policy,float(np.mean(data)),float(np.median(data)),flush=True)
if __name__=='__main__':
    replay()
