"""Check the saved transfer and binary alternative tasks without optimizer imports.

No holdout tuning or distribution fitting. Regenerates candidate pairing,
training feature centering, expert weights, scores and test families from
the frozen model files. Requires gate_transfer_report.py outputs.
"""
from common import np, ROOT, table, save
from gateaudit_mix import REF, GROUPS, NS, gate, protect, contrast, adjust
from gateaudit_scores import MAIN as ORIGINAL
from scipy.special import logsumexp, erf, expit

NEW = 'QRSTUV'
ALL = GROUPS + NEW
POOL = ('first','bias','prior','global','plain','raw','raw_cv','anti','anti_half',
        'full','physical_full','linear','no_skew','slow_tensor')
ADAPT = ('plain','unit','constant','anti','full','physical_full','shift','affine',
         'original','pilot','micro','first')
TASKS = [('original', NS, 'local_slow', ORIGINAL), ('pool', (512,8192), 'slow', POOL),
         ('adaptive', (512,8192), 'adaptive', ADAPT)]
FIELDS = ('density','logp','accuracy','neg_brier','unguarded','rawp','axis0','axis1','space0','space1')


def read_np(folder, stem):
    with np.load(ROOT/folder/(stem+'.npz'),allow_pickle=False) as f:
        return {k:v for k,v in f.items()}


def source(k,r):
    return (3980000000 + GROUPS.index(k)*1000000 if k in GROUPS else
            4010000000 + NEW.index(k)*1000000) + 40000*r


def paired(k,r):
    item = read_np('gatetrans_data',f'probe_{k}_{r:02d}')
    original = read_np('gateform_data',f'test_{k}_{r:02d}') if k in GROUPS else item
    assert int(item['seed']) == int(original['seed']) == source(k,r)
    x = {p:original['b__'+p] for p in ('X','Xphysical','local','slow')}
    u = {p:item['alt__'+p] for p in x}
    y = original['Y']
    n = len(y)
    assert n == (1536 if k in GROUPS else 1024)
    rng = np.random.default_rng(source(k,r)+26000)
    j = rng.integers(2,size=n)
    step = .1*(1.+rng.integers(2,size=n))
    assert np.array_equal(j,item['component']) and np.array_equal(step,item['spacing'])
    def transform(g):
        a = g.copy()
        idx = np.arange(n)
        side = np.floor((g[idx,j]+.8)/step).astype(int)%2
        a[idx,j] += np.where(side == 0, step, -step)
        return a
    assert np.array_equal(x['X'][:,12:16],u['X'][:,12:16])
    a,b = x['X'][:,16:18], u['X'][:,16:18]
    err = max(abs(transform(a)-b).max(),abs(transform(b)-a).max())
    assert err < 1.e-12 and abs(b).max()<.8
    return x,u,y,j,step,err


def shape(X,kind):
    if kind=='constant':
        return np.zeros((len(X),1))
    assert kind=='shape'
    h, b, trace = np.expm1(X[:,[28,30,32]]).T
    s = np.sqrt(trace)*.5
    alpha = 4.*np.log(s)+X[:,31]+2.*np.log(2.*np.pi)
    amplitude = np.expm1(X[:,25])
    cdf = .5*(1.+erf((amplitude-4.)/(2.*s)))
    return np.column_stack([np.log1p(30.*h),np.log1p(30.*b),np.log((.005+b)/(.005+h)),
                            np.log(s),np.log1p(np.maximum(alpha,0.)),np.log1p(amplitude),cdf])


def pooled_files(r):
    pool = read_np('gatetrans_models', f'pooled_{r:02d}')
    model = read_np('gateadapt_models',f'adapt_{r:02d}')
    assert int(pool['seed'])==4020000000+40000*r and int(model['seed'])==4050000000+40000*r
    which = (np.arange(8192)+r)%7
    tx = {'X':np.empty((8192,33)), 'Xphysical':np.empty((8192,33))}
    for i,k in enumerate(GROUPS):
        with np.load(ROOT/'gateform_cache'/f'train_{k}_{r:02d}.npz',allow_pickle=False) as f:
            assert int(f['seed']) == int(pool['source'][i]) == int(model['source'][i]) == source(k,r)
            for key in tx:
                tx[key][which==i] = f['a__'+key][:(which==i).sum()]
    err = 0.
    for n in (512,8192):
        hist = np.bincount(which[:n])
        assert np.array_equal(pool[f'{n}_composition'],hist) and np.ptp(hist)<=1
    for f in (pool,model):
        for key,value in f.items():
            if not key.endswith('__mean'):
                continue
            head = key[:-4]
            size = int(f[head+'n'])
            n = int(head.split('_')[0])
            assert size == (n//2 if 'anti_half' in head else n)
            if f is pool and 'raw' in head:
                assert np.array_equal(np.flatnonzero(f[head+'mask']), np.arange(12,23))
            X = tx['Xphysical' if f[head+'physical'] else 'X'][:size]
            if f is model:
                X = shape(X,str(f[head+'basis']))
            std = f[head+('std' if f is model else 'scale')]
            err = max(err,np.max(abs(value-X.mean(0))),np.max(abs(std-np.maximum(X.std(0),.0001))))
    assert err < 1.e-11
    return pool,model,err


def net(d,f,tag):
    get = lambda key: f[tag+'__'+key]
    X = d['Xphysical' if bool(get('physical')) else 'X']
    residual = tag+'__origin' in f
    if residual:
        assert str(get('origin'))=='physical'
        prior = gate(X)
        # Exact support. Compare with the saved numerical -1000 convention.
        offset = np.full_like(prior,-np.inf)
        np.log(prior,out=offset,where=prior>0.)
        x = np.clip((shape(X,str(get('basis')))-get('mean'))/get('std'),-4.,4.)
        count = int(get('depth'))
        raw = d['local']
    else:
        offset = get('prior')
        x = np.clip((X-get('mean'))/get('scale'),-5.,5.)*get('mask')
        count = 3
        raw = d[str(get('tensor'))]
    for i in range(count):
        x = x@get(f'W{i}')+get(f'B{i}')
        if i+1<count:
            x = x*expit(x)
    z = x+offset
    # Normalize first. If only one component has positive prior, integrating
    # it as (raw + z) - z can turn a mathematical tie into a rounding error.
    normalized = z-logsumexp(z,axis=1,keepdims=True)
    return logsumexp(raw+normalized,axis=1)


def predictions(d, f, pool, model, mode, n, names):
    out = []
    v = d['local']
    base = {'first':0,'bias':7,'poly':3}
    for name in names:
        if name in base:
            a = v[:,base[name]]
        elif name in ('pilot','micro','prior','global'):
            if name=='global':
                p = f[f'weights_{n}_local'] if mode=='original' else pool[f'{n}_global']
            elif name=='prior':
                p = REF
            else:
                p = gate(d['Xphysical' if name=='micro' else 'X'])
            a = logsumexp(v,b=p,axis=1)
        elif mode=='adaptive' and name=='original':
            a = net(d,pool,f'{n}_slow')
        else:
            src = {'original':f,'pool':pool,'adaptive':model}[mode]
            a = net(d,src,f'{n}_{name}')
        out.append(a)
    return np.column_stack(out)


def metrics(y,g,h,axis,step):
    a,b = protect(g,y),protect(h,y)
    logp = a-np.logaddexp(a,b)
    err = expit(b-a)
    win = (a>b)+.5*(a==b)
    axes = [logp[axis==j].mean(0) for j in range(2)]
    bins = [logp[step==u].mean(0) for u in (.1,.2)]
    return np.stack([a.mean(0),logp.mean(0),win.mean(0),-(err**2).mean(0),
                     g.mean(0),(g-np.logaddexp(g,h)).mean(0),*axes,*bins],axis=1)


def analyze(observed):
    groups = {i:[] for i in ('binary','accuracy','brier','pool','adapt','groups')}
    for mode,budgets,main,others in TASKS:
        subsets = [('old',GROUPS), *[(k,k) for k in GROUPS]]
        if mode!='original':
            subsets += [('new',NEW[:4]),('boundary',NEW[-2:]), *[(k,k) for k in NEW]]
        for group,members in subsets:
            for n in budgets:
                score = np.mean([[observed[k,r,mode,n] for r in range(20)] for k in members],axis=0)
                for i,name in enumerate(others,1):
                    for j,metric in enumerate(FIELDS[:4]):
                        if len(members)==1:
                            target = 'groups'
                        elif mode=='original' and group=='old' and j>0:
                            target = ('binary','accuracy','brier')[j-1]
                        elif mode!='original' and group=='new' and j<2:
                            target = 'pool' if mode=='pool' else 'adapt'
                        else:
                            continue
                        z = contrast(score[:,0,j]-score[:,i,j])
                        groups[target].append(dict(mode=mode,n=n,group=group,first=main,second=name,metric=metric,**z))
    summary = []
    keys = ('mode','n','group','first','second','metric')
    def node(r):
        return tuple(str(r[k]) for k in keys)
    for family,values in groups.items():
        prior = {node(row):row for row in table('gatetrans_'+family)}
        assert len(prior)==len(values)
        adjust(values)
        for r in values:
            item = prior[node(r)]
            err = max(abs(float(item[q])-r[q]) for q in ('delta','lo','hi','wins','losses','p','sign'))
            err = max(err,abs(float(item['holm'])-r['p_holm']),
                      abs(float(item['holm_sign'])-r['sign_holm']))
            assert err < 1.e-8 and int(item['both'])==r['result'], (family,r,item)
            summary.append(dict(r,family=family,error=err))
    save('gateaudit_transfer_stats',summary)
    print('transfer statistics',len(summary),max(r['error'] for r in summary))


def main():
    prior = table('gatetrans_runs')
    original = {(row['group'],int(row['r']),row['mode'],int(row['n']),row['key']): row for row in prior}
    assert len(prior)==len(original)==(14*3*7+2*(15+13)*13)*20
    observed = {}
    rows = []
    for r in range(20):
        pool,model,prep = pooled_files(r)
        for k in ALL:
            x,u,y,axis,step,symmetric = paired(k,r)
            f = read_np('gateform_models',f'net_{k}_{r:02d}') if k in GROUPS else None
            for mode, budgets, target, others in TASKS:
                if mode=='original' and k not in GROUPS:
                    continue
                names = (target,*others)
                for n in budgets:
                    A, B = [predictions(d,f,pool,model,mode,n,names) for d in (x,u)]
                    value = metrics(y,A,B,axis,step)
                    observed[k,r,mode,n] = value
                    saved = np.asarray([[float(original[k,r,mode,n,t][s]) for s in FIELDS] for t in names])
                    err = abs(value-saved)
                    entry = dict(group=k,repeat=r,n=n,mode=mode,reversible=symmetric,normalization=prep,
                                 **dict(zip(FIELDS,err.max(0))))
                    rows.append(entry)
                    assert np.max(err)<1.e-8, entry
        if r%5==4:
            print('through',r,flush=True)
    save('gateaudit_transfer',rows)
    analyze(observed)


if __name__=='__main__':
    main()
