"""Read-only replay of the angle allocator without fitting or using its DP.

Enumerate every monotone, exact-budget allocation of 512 items. Validate
selected models on the designated calibration batches. Recover rankings
and evaluation metrics only after the models and counts are fixed.
"""
from common import np, save, ROOT, table
from gateaudit_mix import protect, gate, contrast, adjust
from gateaudit_transfer import read_np, shape, source
from scipy.special import logsumexp

DESIGNS = 'IJKLMN'
EXAM = 'QRSTUV'
B = 512
M = np.array([11,21,41,81,161])
SCHEDULE = ('v','peak','probe','raw_nn','slow_nn','probe_nn','joint_nn','joint_tree',
            'polar_nn','shape_nn','micro_nn','slow_tree')
FIXED = ('fixed','lab','warped','hermite')


def data(k,r):
    d = read_np('curve_data',f'{k}_{r:02d}')
    assert int(d['s'])==source(k,r) and int(d['r'])==r and str(d['k'])==k
    old = k in DESIGNS
    n = 768 if old and r<4 else B
    assert int(d['n'])==(768 if old else B)
    folder,stem = ('gateform_data','test') if old else ('gatetrans_data','probe')
    with np.load(ROOT/folder/f'{stem}_{k}_{r:02d}.npz',allow_pickle=False) as z:
        assert int(z['seed'])==source(k,r)
        x,p = z['b__X'][:n], z['b__Xphysical'][:n]
        y,local = z['Y'][:n], z['b__local'][:n]
        assert np.array_equal(x,d['X'][:n]) and np.array_equal(z['peak'][:n],d['sat'][:n])
    ref = protect(logsumexp(local,b=gate(x),axis=1)[:,None],y)[:,0]
    assert np.max(abs(ref-d['ref'][:n]))<1.e-10
    return dict(X=x,Xp=p,C=d['C'][:n],error=d['error'][:n],ref=d['ref'][:n],
                sat=d['sat'][:n]>4.,**{q:d[q] for q in FIXED[1:] if not old})


def visible(d,name):
    x = d['Xp'] if name=='micro_nn' else d['X']
    if name=='v':return x[:,28]
    if name=='peak':return x[:,25]
    if name=='probe':return d['C'][:,4]
    if name=='raw_nn':return x[:,12:23]
    if name=='polar_nn':return np.column_stack([x[:,1:12],x[:,18:23]])
    f = shape(x,'shape')
    if name=='shape_nn':return f
    h = np.column_stack([f,x[:,1:12],x[:,18:25]])
    if name in ('slow_nn','slow_tree','micro_nn'):return h
    t = np.log(d['C']+1.e-8)
    if name=='probe_nn':return t
    if name in ('joint_nn','joint_tree'):return np.column_stack([t,h])
    raise ValueError(name)


def order(d,name,net):
    a = visible(d,name)
    if name.endswith('_nn'):
        x = (a-net['mean'])/net['std']
        x = np.maximum(-6.,np.minimum(6.,x))
        for j in range(3):
            x = x@net[f'W{j}']+net[f'B{j}']
            if j<2:x[x<0.]=0.
        keys = x[:,0]*float(net['scale'])+float(net['mu'])
    elif name.endswith('_tree'):
        keys = np.full(B,float(net['offset']))
        for t in net['trees']:
            p = np.zeros(B,dtype=int)
            for _ in range(len(t)):
                rows = np.flatnonzero(t[p,0]==0.)
                if not len(rows):break
                nodes = t[p[rows]]
                values = a[rows,nodes[:,1].astype(int)]
                p[rows] = np.where(values<=nodes[:,2],nodes[:,3],nodes[:,4]).astype(int)
            assert np.all(t[p,0]==1.)
            keys += t[p,5]
    else:
        keys = a
    assert keys.shape==(B,) and np.isfinite(keys).all()
    return np.lexsort((np.arange(B),-keys))


def counts():
    rows = []
    for a in range(1+B//15):
        for b in range(1+(B-15*a)//7):
            for c in range(1+(B-15*a-7*b)//3):
                d = B-15*a-7*b-3*c
                z = B-a-b-c-d
                rows.append((z,d,c,b,a))
    q = np.asarray(rows)
    assert np.min(q)==0 and np.all(q@M==B*21) and np.all(q.sum(1)==B)
    return q


def score_order(errors,z):
    # Costs over each rank interval, largest rank score uses the finest grid.
    lens = np.cumsum(z[:,::-1],1)
    ends = np.column_stack([np.zeros(len(z),int),lens])
    prefix = np.vstack([np.zeros((1,5)),np.cumsum(errors[:,::-1],axis=0)])
    return sum(prefix[ends[:,i+1],i]-prefix[ends[:,i],i] for i in range(5))/B


def baseline(d,what):
    e = abs(d['error'][:,:4])
    if what=='ln':
        return np.log(e+1.e-10).mean(1)
    v = e*5.**np.arange(4)
    if what=='soft':return np.log1p(v.mean(1)*1.e4)
    if what=='tail':return np.log1p(v.max(1)*1.e3)
    raise ValueError(what)


def calibration():
    train = [data(k,r) for k in DESIGNS for r in range(4)]
    train = {q:np.concatenate([d[q]for d in train],axis=0) for q in train[0]}
    valid = [data(k,r) for k in DESIGNS for r in (4,5)]
    candidate = counts()
    chosen = {q['policy']:q for q in table('curve_learning_selection')}
    dev = table('curve_learning_dev')
    diagnostics,models = [],{}
    for name in SCHEDULE:
        m = read_np('curve_models',name)
        assert str(m['policy'])==name
        objective = str(m['objective'])
        opt = min((r for r in dev if r['policy']==name),key=lambda r:float(r['mae']))
        assert opt==chosen[name] and objective==opt['objective']
        picked = np.array([int(opt['M'+str(v)]) for v in M])
        assert np.array_equal(picked,m['counts'])
        normal = 0.
        if name.endswith('_nn'):
            x = visible(train,name)
            z = baseline(train,objective)
            std = x.std(0)
            std[std<1.e-14] = 1.
            normal = max(abs(z.mean()-float(m['mu'])),abs(z.std()-float(m['scale'])),
                         abs(x.mean(0)-m['mean']).max(),abs(std-m['std']).max())
        matrix = np.mean([abs(d['error'][order(d,name,m)]) for d in valid],axis=0)
        scores = score_order(matrix,candidate)
        direct = score_order(matrix,picked[None])[0]
        gap = direct-scores.min()
        error = abs(direct-float(opt['mae']))
        assert max(normal,gap,error)<1.e-11,(name,normal,gap,error)
        diagnostics.append(dict(policy=name,candidates=len(scores),normal=normal,
                    best=scores.min(),selected=direct,gap=gap,discrepancy=error,
                    minimizers=int(np.sum(scores<=scores.min()+1.e-16)),budget=int(picked@M)))
        models[name] = m
    save('gateaudit_schedule_calibration',diagnostics)
    print('allocations',len(candidate),'largest calibration discrepancy',
          max(max(r[k] for k in ('normal','gap','discrepancy')) for r in diagnostics),flush=True)
    return models


def score(d,name,models):
    if name=='fixed':err = d['error'][:,1]
    elif name in FIXED:err = d[name]
    else:
        m = models[name]
        ids = order(d,name,m)
        levels = np.repeat(np.arange(5)[::-1],m['counts'][::-1])
        assert M[levels].sum()==B*21
        err = np.empty(B)
        err[ids] = d['error'][ids,levels]
    dev = abs(err)
    sat = d['sat']
    return dict(mae=dev.mean(),bias=err.mean(),sq=(err**2).mean(),sat=sat.mean(),
                sat_err=dev[sat].sum()/B,normal_err=dev[~sat].sum()/B,
                max=dev.max(),p99=np.quantile(dev,.99),above=(dev>.01).mean(),bad=(dev>.1).mean(),
                ref=d['ref'].mean(),observed=(d['ref']+err).mean())


def replay(models):
    target = {(r['group'],int(r['r']),r['policy']):r for r in table('curve_runs')}
    rows = []
    assert len(target)==1920
    scores = {}
    for k in EXAM:
        for r in range(20):
            d = data(k,r)
            for name in SCHEDULE+FIXED:
                key = k,r,name
                entry = score(d,name,models)
                err = max(abs(float(target[key][q])-v) for q,v in entry.items())
                assert err<1.e-9,(key,err)
                rows.append(dict(group=k,r=r,policy=name,error=err))
                scores[key] = entry['mae']
    save('gateaudit_schedule_scores',rows)
    print('replayed',len(rows),'max error',max(r['error']for r in rows),flush=True)
    return scores


def analyze(scores):
    tests = []
    for name,members in [('primary',['new']),('groups',list(EXAM))]:
        original = {(q['group'],q['second']):q for q in table('curve_'+name)}
        values = []
        for group in members:
            devices = 'QRST' if group=='new' else group
            def mean(method):
                return np.mean([[scores[k,r,method] for r in range(20)] for k in devices],axis=0)
            target = mean('slow_nn')
            for key in SCHEDULE+FIXED:
                if key=='slow_nn':continue
                baseline = mean(key)
                values.append(dict(group=group,policy=key,ratio=target.mean()/baseline.mean(),
                                   **contrast(baseline-target)))
        assert len(original)==len(values)
        adjust(values)
        for item in values:
            ref = original[item['group'],item['policy']]
            err = max(abs(item[k]-float(ref[k]))for k in ('ratio','delta','lo','hi','wins','losses','p','sign'))
            err = max(err,abs(item['p_holm']-float(ref['holm'])),
                      abs(item['sign_holm']-float(ref['holm_sign'])))
            assert err<1.e-7 and item['result']==int(ref['both']),(item,ref)
            tests.append(dict(item,error=err))
    save('gateaudit_schedule_stats',tests)
    print('tests',len(tests),'largest difference',max(r['error'] for r in tests))


if __name__=='__main__':
    analyze(replay(calibration()))
