"""Retrospective complete-data versus marginal decomposition, no parameter tuning.

Replays only the first observed physical outcome in each original formal
holdout block. The hidden category is used to evaluate a separate loss.
The predictors, including the three fixed physical gates, are unchanged.
"""
from common import np, save
from gateaudit_mix import gate, GROUPS, NS, REF, protect, contrast
from gateaudit_scores import fetch, project
from gateaudit_density import physical_reference
from gate_experts import SPEC, conditions, physical, draws
from gate_discrete import categories
from scipy.special import logsumexp

COMPARED = ('local_slow', 'local_full', 'local_linear', 'local_plain', 'local_anti', 'global')
NAMES = ('balanced', 'pilot', 'micro', 'prior', 'first') + tuple(
    f'{n}_{k}' for n in NS for k in COMPARED)


def replay(d, s, y, X):
    n = len(y)
    z,t = conditions(n,s+15000)
    dx = np.column_stack((z[:,0].real,z[:,0].imag,z[:,1].real,z[:,1].imag,t))
    assert np.array_equal(X[:,12:18],dx)
    angle, logmass = categories(d)
    logpc, labels = [], []
    err = 0.
    for j in range(0,n,1024):
        a = slice(j,j+1024)
        e,c = draws(len(z[a]), d, s+15001+100*(j//1024))
        q = physical(z[a],t[a],e,c,d,False)
        real = q['end'].view(float).reshape(-1,4)
        err = max(err, np.max(abs(y[a]-real)))
        terminal = d.nu*np.sqrt(d.h)*c.sum(axis=(1,2))
        ids = np.argmin(abs(terminal[:,None]-angle),axis=1)
        val = physical_reference(d,z[a],t[a],y[a],angle[ids])[0]
        logpc.append(logmass[ids])
        labels.append(val)
    assert err < 1.e-10
    return np.concatenate(labels),np.concatenate(logpc),err


def predict_gate(name,w,X,P):
    if name == 'prior':
        return REF
    if name == 'first':
        return np.eye(8)[0]
    if name in ('pilot','balanced','micro'):
        return gate(P if name == 'micro' else X, 1. if name == 'balanced' else .5)
    if name.endswith('_global'):
        return w['weights_'+name.split('_')[0]+'_local']
    model = {key.split('__')[-1]:w[key] for key in w.files if key.startswith(name+'__')}
    assert not model['physical'] and not model['gaussian'] and not model['raw']
    return np.exp(project(X,model))


def eval_one(k,j):
    d = SPEC[k]
    s = 3980000000 + 1000000*GROUPS.index(k)+40000*j
    with fetch('data','test',k,j) as f, fetch('models','net',k,j) as w, \
         fetch('scores','score',k,j) as g:
        assert int(f['seed']) == int(g['seed']) == int(w['s']) == s
        y = f['Y']
        LL = f['b__local']
        X,P = f['b__X'], f['b__Xphysical']
        component, logpc, err = replay(d,s,y,X)
        raw, keys = g['raw'], list(g['keys'])
        rows = []
        for name in NAMES:
            p = predict_gate(name,w,X,P)
            complete = logsumexp(component,b=p,axis=1)
            marginal = logsumexp(LL,b=p,axis=1)
            posterior = complete + logpc - marginal
            if name in keys:
                assert np.max(abs(marginal-raw[:,keys.index(name)])) < 1.e-8
            assert np.isfinite(complete).all() and np.max(posterior)<1.e-8
            if k == 'O':
                assert np.max(abs(posterior)) < 1.e-8
            rows.append(dict(group=k,repeat=j,seed=s,method=name,complete=complete.mean(),
                             marginal=marginal.mean(),posterior=posterior.mean(),mass=logpc.mean(),
                             protected=protect(marginal[:,None],y).mean(),replay=err))
        return rows


def main():
    rows = []
    for k in GROUPS:
        for j in range(20):
            rows += eval_one(k,j)
        print(k,'complete',len(rows),flush=True)
    index = {(r['group'],r['repeat'],r['method']):r for r in rows}
    assert len(rows) == len(index) == 140*len(NAMES)
    save('gateaudit_labels',rows)
    details = []
    for group in [*GROUPS,'all']:
        def col(name,key):
            return np.array([np.mean([index[k,j,name][key]
                for k in (GROUPS if group=='all' else group)]) for j in range(20)])
        for n in NS:
            target = f'{n}_local_slow'
            baselines = ['balanced','pilot','micro','prior','first']
            baselines.extend(f'{n}_{k}' for k in COMPARED if k!='local_slow')
            for name in baselines:
                out = dict(group=group, n=n, first=name, second=target)
                for field in ('complete','marginal','posterior','protected'):
                    result = contrast(col(name,field)-col(target,field))
                    for k in ('delta','se','lo','hi'):
                        out[field+('_'+k if k!='delta' else '')] = result[k]
                out['guard_shift'] = out['protected']-out['marginal']
                assert abs(out['complete']-out['marginal']-out['posterior']) < 1.e-9
                details.append(out)
                if group=='all' and name in ('pilot',f'{n}_local_plain', f'{n}_local_anti',f'{n}_global'):
                    print(n,name,*[format(out[field],'.7g') for field in
                          ('complete','marginal','posterior','protected')],flush=True)
    save('gateaudit_labels_comparison',details)


if __name__ == '__main__':
    main()
