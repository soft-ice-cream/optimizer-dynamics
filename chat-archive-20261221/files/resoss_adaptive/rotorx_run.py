"""Train source-domain gates and fully crossed condition-and-speed holdouts."""
from rotorx_model import *
SOURCE=tuple(range(2300300000,2300300005))
LOCAL=('raw','canon','harmonic','edges','half','split','reverse','frozen')
PRIMARY=('shared_proj','jointgru','selection','wide_cv_clip','canon','harmonic','edges','split','reverse','frozen','spectral0','stack')
TRANSFER=tuple(k for k in LOCAL if k not in ('raw','half'))+('stack',)
def local_seeds(f):return tuple(2300400000+100*f+j for j in range(3))
def local_name(f):return 'local'+str(f)
def partitions(d,f):
    ids=np.unique(d['ids'])
    test=d['ids']==ids[f]
    i=np.flatnonzero(test)[0]
    other=(d['condition']!=d['condition'][i])&(d['frequency']!=d['frequency'][i])
    order=np.array([int(q.rsplit('_',1)[1])for q in d['note']])
    train=other&(order<=40)
    valid=other&(order>40)
    assert len(ids)==24
    assert np.array_equal([np.sum(x)for x in (train,valid,test)],[2400,600,200])
    assert not np.any(train&test)and not np.any(valid&test)
    for x in ('note','source'):
        assert not (set(d[x][test])&set(d[x][other])or set(d[x][train])&set(d[x][valid]))
    for x in ('frequency','condition'):
        assert not set(d[x][test])&set(d[x][other])
    return train,valid,test
def cut(d,idx):
    return {k:v[idx] for k,v in d.items()if isinstance(v,np.ndarray)}
def locals_run(worker=0,total=1):
    d=data('rotor2',True);z=load(file('rotor2'))
    rows=[]
    for f in range(worker,24,total):
        t0=time.perf_counter()
        a,b,c=partitions(d,f);tr=cut(z,a);va=cut(z,b)
        for seed in local_seeds(f):
            for k in LOCAL:
                dest=weights_file(k,seed,local_name(f))
                if dest.exists():model=load(dest)
                else:
                    t=time.perf_counter()
                    model=fit(tr,d['target'][a],np.ones(a.sum()),va,d['target'][b],np.ones(b.sum()),k,seed)
                    model.update(seconds=time.perf_counter()-t,fold=f)
                    archive(dest,model,True)
                rows.append(dict(fold=f,arm=k,seed=seed,valid=float(model['valid']),epoch=int(model['epoch']),
                           reload=float(model['err']),seconds=float(model['seconds'])))
        print('Local',f,len(rows),round(time.perf_counter()-t0,1),flush=True)
    write(f'local_train_{worker}_{total}',rows)
def source_run(worker=0,total=1):
    for seed in SOURCE[worker::total]:source(seed,DEV,False)
if __name__=='__main__':
    name=sys.argv[1]
    {'local':locals_run,'source':source_run}[name](*map(int,sys.argv[2:]))
