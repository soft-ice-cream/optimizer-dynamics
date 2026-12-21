"""Exploratory two-fold coefficient estimation after the pilot variance check."""
from label_control import *
import label_eval as ev
import label_fit as lf
from paired_stats import adjust
from calibrated_test import wilson
from common import table

CROSS = ('cross_mix','cross_hp')


def cross_train(idx, law, j, method):
    name, eps, lam, _ = CASES[idx]
    c = eps*lam**2/.06
    common = 931000000 + idx*1000000 + j*50000
    seed = common + LAWS.index(law)*20000
    all_three = method == 'cross_mix'
    used = BUDGET // (3 if law == 'independent' and all_three else 1)
    t0 = time.perf_counter()
    x, y, d = sample(seed, eps, lam, law, used, all_three)
    t1 = time.perf_counter()
    if not all_three:
        # Placeholder column ignored by pair_coeff and the final training target.
        y[:, :, 1] = 0.
    w = init(common+45000, x.shape[-1])
    m = len(x)//2
    assert 2*m == len(x)
    blocks = [slice(0,m), slice(m,None)]
    coefs = []
    C = []
    for fold in blocks:
        mat = covariance((x[fold], y[fold], d), w, c)
        coefs.append(minimum(mat) if all_three else pair_coeff(mat))
        C.append(mat)
    output = np.zeros_like(y)
    for s, fold in enumerate(blocks):
        output[fold, :, 0] = y[fold] @ coefs[1-s]
    t2 = time.perf_counter()
    fitted = train((x,output,d), UNITS[0], len(x), w, common+46000, c)
    t3 = time.perf_counter()
    assert all(np.isfinite(v).all() for v in fitted)
    check = 0.
    for k, mat in enumerate(C):
        assert abs(coefs[k].sum()-1.) < 1.e-12
        sample0 = (x[blocks[k]], y[blocks[k]], d)
        test = all_grads((sample0[0][:8],sample0[1][:8],d), w, c)
        expected = coefs[1-k] @ test.mean(0)
        observed = grads(sample0[0][:8], output[blocks[k],:,0][:8], d, w, c)
        check = max(check, abs(expected - np.concatenate([a.ravel() for a in observed])).max())
    assert check < 1.e-10
    meta = dict(case=name,law=law,key=method,rep=j,seed=seed,paths=BUDGET,inputs=used,
                groups=len(x), per_fold=m, simulation=t1-t0, fitting=t2-t1, optimization=t3-t2,
                elapsed=t3-t0, error=check)
    for s in (0,1):
        for k,label in enumerate(METHODS[:3]):
            meta[f'{label}_{s}'] = coefs[s][k]
    return fitted, meta, np.stack(C)


def fit():
    report = []
    start = time.perf_counter()
    for idx, (name, eps, lam, _) in enumerate(CASES):
        cache, matrices = {}, {}
        for h,law in enumerate(LAWS):
            for j in range(REPS):
                for key in CROSS:
                    w,row,C = cross_train(idx, law, j, key)
                    report.append(row)
                    base = f'{law}__{j}__{key}'
                    for k,p in enumerate(w):
                        cache[base+f'__{k}'] = p
                    matrices[base] = C
                if (j+1) % 5 == 0:
                    print('folds',name,law,j+1,round(time.perf_counter()-start,2),flush=True)
        np.savez_compressed(ROOT/f'label_cross_models_{name}.npz', **cache)
        np.savez_compressed(ROOT/f'label_cross_cov_{name}.npz', **matrices)
    save('label_cross_training', report)


def evaluate():
    import sensor_physics as sp
    sp.torch.set_num_threads(1)
    elapsed = time.perf_counter()
    check = 0.
    for i, (name, eps, lam, n) in enumerate(CASES):
        c = eps * lam**2 / .06
        original = ev.load_models(name)
        control_key = 'triple__0__hard'
        bank = {control_key:original[control_key]}
        with np.load(ROOT/f'label_cross_models_{name}.npz',allow_pickle=False) as obj:
            for law in LAWS:
                for j in range(REPS):
                    for key in CROSS:
                        base = f'{law}__{j}__{key}'
                        bank[base] = [obj[base+f'__{k}'] for k in range(6)]
        groups = ev.pack(bank)
        data = []
        with np.load(ROOT/f'label_scores_{name}.npz',allow_pickle=False) as orig:
            control = orig['scores'][:,:,list(orig['keys']).index(control_key)]
            seeds = orig['seeds'].reshape(3, -1)
        for split in (0,1,2):
            pieces = []
            for seed in seeds[split]:
                z = sp.draw(ev.BLOCK, int(seed), eps, lam, 'cpu', on=(split == 2))['single']
                f = features(z,eps)
                q = c * ev.evaluate(f,groups)
                pieces.append(q.reshape(-1,n,len(bank)).sum(1))
            Q = np.concatenate(pieces,axis=0)
            check = max(check, abs(Q[:,0]-control[split]).max())
            assert check < 1.e-9, check
            data.append(Q[:,1:])
            print('cross',name,split,round(time.perf_counter()-elapsed,1),flush=True)
        np.savez_compressed(ROOT/f'label_cross_scores_{name}.npz',keys=list(bank)[1:],scores=np.stack(data))
    record('label_cross_check',dict(replay=check,groups=ev.M, fits=REPS*2*len(LAWS)*len(CASES),
                                   seconds=time.perf_counter()-elapsed))


def summary():
    primary = {(r['case'],r['key']):float(r['power']) for r in table('label_results')}
    rows, avg, pairs = [],[],[]
    for name,eps,lam,n in CASES:
        with np.load(ROOT/f'label_cross_scores_{name}.npz',allow_pickle=False) as obj:
            keys = list(obj['keys'])
            cal,x,y = obj['scores']
        threshold = np.sort(cal,axis=0)[-ev.RANK]
        off = x > threshold
        on = y > threshold
        for j,key in enumerate(keys):
            z,a,b = wilson(off[:,j])
            v,l,h = wilson(on[:,j])
            rows.append(dict(case=name,n=n,key=key,k=ev.RANK,groups=ev.M,threshold=threshold[j],
                             false_positive=z,lo0=a,hi0=b,power=v,lo1=l,hi1=h))
        for law in LAWS:
            for key in CROSS:
                ix = [keys.index(f'{law}__{j}__{key}') for j in range(REPS)]
                v = on[:,ix].mean(0)
                a,b,d = ci(v)
                avg.append(dict(case=name,law=law,key=key,n=n,power=a,low=b,high=d,sd=v.std(ddof=1),
                              false_positive=off[:,ix].mean(),reps=REPS))
                for other in [key[6:], 'hard', 'path'] + (['measurement'] if key=='cross_mix' else []):
                    ref = np.array([primary[name,f'{law}__{j}__{other}'] for j in range(REPS)])
                    pairs.append(ev.paired(name,law,key,other,v-ref,True))
    assert adjust(pairs)==42
    save('label_cross_results',rows)
    save('label_cross_average',avg)
    save('label_cross_differences',pairs)
    for r in avg:
        print(r['case'],r['law'],r['key'],round(r['power'],4),flush=True)


if __name__ == '__main__':
    fit()
    evaluate()
    summary()
