"""Check the calibrated cost network and exact-budget allocation.

Implements the multiple-choice knapsack by shifted vectors with a first-index
tie convention. No model training. Reads the second half of evaluation data
only when all validation checks on frozen parameters have succeeded.
"""
from common import np, ROOT, save, table
from gateaudit_mix import gate, protect, adjust, contrast
from gateaudit_transfer import read_np, source, shape
from gateaudit_scheduler import DESIGNS, EXAM, order, B, M
from scipy.special import logsumexp

NETS = ('raw','slow','probe','spectrum','combined')
RULES = ('peak','rough','visible')
FIXED = ('uniform4','uniform8','uniform16','spline')
OLD = ('v_old','slow_nn_old','v_new','slow_nn_new')
OTHERS = ('raw','probe','combined')+RULES+FIXED+('uniform12',)+OLD
PRIMARY = ('slow','spectrum')
ALL = PRIMARY+OTHERS
BUDGET = (0,1,3,7,15)
IDS = np.arange(B)


def block(k,r):
    d = read_np('curve_refined',f'{k}_{r:02d}')
    assert int(d['seed'])==source(k,r) and int(d['r'])==r and str(d['group'])==k
    assert d['error'].shape==(B,5) and d['C'].shape==(B,16)
    old = k in DESIGNS
    use = slice(0,B) if old else slice(B,2*B)
    folder,stem = ('gateform_data','test') if old else ('gatetrans_data','probe')
    with np.load(ROOT/folder/f'{stem}_{k}_{r:02d}.npz',allow_pickle=False) as z:
        assert int(z['seed'])==source(k,r)
        x,y = z['b__X'][use], z['Y'][use]
        assert np.array_equal(x,d['X']) and np.array_equal(z['peak'][use],d['sat'])
        ref = protect(logsumexp(z['b__local'][use],b=gate(x),axis=1)[:,None],y)[:,0]
        assert np.max(abs(ref-d['ref']))<1.e-9
    if not old:
        assert np.max(abs(d['old'][:,1]-d['alt'][:,0]))<1.e-8
    return d


def inputs(d,name):
    x,c = d['X'],d['C']
    if name=='raw':return x[:,12:23]
    if name=='slow':return np.column_stack((shape(x,'shape'),x[:,1:12],x[:,18:25]))
    if name=='probe':return np.log(c[:,:8]+1.e-8)
    z = np.column_stack([np.log(c+1.e-7),np.maximum(0.,c[:,8]-4.),np.minimum(4.,c[:,8]),x[:,18:23]])
    if name=='spectrum':return z
    if name=='combined':return np.column_stack([z,shape(x,'shape'),x[:,1:12],x[:,23:25]])
    raise ValueError(name)


def error_model(d,name,m):
    x = np.clip((inputs(d,name)-m['mean'])/m['std'],-6.,6.)
    for j in range(3):
        x = x@m[f'W{j}']+m[f'B{j}']
        if j!=2:x = np.maximum(x,0.)
    labels = x*m['scale']+m['mu']
    p = float(m['power'])
    if p:
        predicted = np.maximum(0.,labels)**(1./p)
    else:
        predicted = np.exp(np.clip(labels,-25.,4.))
    return np.column_stack([predicted,np.zeros(B)])


def knapsack(loss):
    trace = np.empty((B,B+1),np.int8)
    history = np.full(B+1,np.inf)
    history[0] = 0.
    choices = np.full((5,B+1),np.inf)
    for i in range(B):
        for j,unit in enumerate(BUDGET):
            np.add(history[:B+1-unit],loss[i,j],out=choices[j,unit:])
        trace[i] = np.argmin(choices,axis=0)
        history = np.minimum.reduce(choices)
    n = B
    status = np.empty(B,int)
    for i in range(B-1,-1,-1):
        status[i] = j = trace[i,n]
        n -= BUDGET[j]
    assert n==0 and M[status].sum()==B*21
    assert abs(loss[IDS,status].sum()-history[B])<=1.e-10*(1.+abs(history[B]))
    return status


def selected(d,name,m):
    if name in NETS:
        return knapsack(error_model(d,name,m))
    if name=='visible':
        primary = secondary = d['X'][:,28]
    else:
        secondary = np.log1p(d['C'][:,4])
        primary = d['C'][:,8] if name=='peak' else secondary
    order0 = np.lexsort((IDS,-primary))
    eligible = order0[primary[order0]>float(m['threshold'])][:B//15]
    used = np.zeros(B,int)
    used[eligible] = 4
    other = np.lexsort((IDS,-secondary))
    u = other[used[other]==0]
    used[u[:B-len(eligible)*15]] = 1
    assert M[used].sum()==B*21
    return used


def calibrate():
    train = [block(k,r) for k in DESIGNS for r in range(4)]
    train = {q:np.concatenate([d[q]for d in train],axis=0) for q in ('X','C','error')}
    valid = [block(k,r)for k in DESIGNS for r in (4,5)]
    chosen = {q['name']:q for q in table('curve_price_selection')}
    dev = table('curve_price_dev')
    results,models = [],{}
    for name in NETS+RULES:
        m = read_np('curve_price_models','cost_'+name)
        assert str(m['method'])==name
        row = min((r for r in dev if r['name']==name),key=lambda r:float(r['mae']))
        assert row==chosen[name]
        p = float(row['parameter'])
        assert p==float(m['power' if name in NETS else 'threshold'])
        normal = 0.
        if name in NETS:
            a = inputs(train,name)
            e = abs(train['error'][:,:4])
            u = e**p if p else np.log(e+1.e-9)
            scale = a.std(0)
            scale[scale<1.e-14] = 1.
            normal = max(abs(a.mean(0)-m['mean']).max(),abs(scale-m['std']).max(),
                         abs(u.mean(0)-m['mu']).max(),abs(u.std(0)-m['scale']).max())
        levels = [selected(d,name,m) for d in valid]
        errors = np.stack([abs(d['error'][IDS,idx]) for d,idx in zip(valid,levels)])
        avg = np.mean([np.bincount(idx,minlength=5) for idx in levels],axis=0)
        diff = max(abs(errors.mean()-float(row['mae'])),abs(errors.max()-float(row['max'])),
                   abs((errors>.01).mean()-float(row['over'])),
                   np.max(abs(avg-[float(row['M'+str(q)]) for q in M])))
        assert max(diff,normal)<1.e-9,(name,diff,normal)
        results.append(dict(method=name,normal=normal,error=diff,mean=errors.mean(),power_or_threshold=p))
        models[name] = m
    save('gateaudit_prices_calibration',results)
    print('calibration complete',max(max(r['normal'],r['error'])for r in results),flush=True)
    return models


def evaluate(d,name,models,old):
    j = np.ones(B,int)
    if name in FIXED:
        return d['alt'][:,FIXED.index(name)],j
    if name=='uniform12':
        return d['error'][:,1],j
    if name in OLD:
        method = name[:-4]
        idx = order(d,method,old[method])
        j[idx] = np.repeat(np.arange(5)[::-1],old[method]['counts'][::-1])
        return d['old' if name.endswith('old') else 'error'][IDS,j],j
    j = selected(d,name,models[name])
    return d['error'][IDS,j],j


def replay(models):
    old = {k:read_np('curve_models',k) for k in ('v','slow_nn')}
    target = {(q['group'],int(q['r']),q['name']):q for q in table('curve_price_runs')}
    bounds = {(q['group'],int(q['r'])):float(q['hindsight']) for q in table('curve_price_hindsight')}
    assert len(target)==2040
    rows,means = [],{}
    for k in EXAM:
        for r in range(20):
            d = block(k,r)
            sat = d['sat']>4.
            lower = abs(d['error'][IDS,knapsack(abs(d['error']))]).mean()
            assert abs(lower-bounds[k,r])<1.e-10
            for name in ALL:
                q,j = evaluate(d,name,models,old)
                assert M[j].sum()==B*21
                key = k,r,name
                x = abs(q)
                if name in NETS+RULES:assert lower<=x.mean()+1.e-9
                v = dict(mae=x.mean(),bias=q.mean(),sq=(q*q).mean(),max=x.max(),
                         high=(x>.01).mean(),bad=(x>.1).mean(),sat=sat.mean(),
                         sat_err=x[sat].sum()/B,other_err=x[~sat].sum()/B)
                for i,n in enumerate(M):
                    v['M'+str(n)] = np.sum(j==i)
                e = max(abs(float(target[key][n])-a) for n,a in v.items())
                assert e<1.e-9,(key,e)
                rows.append(dict(group=k,r=r,method=name,error=e,hindsight_error=abs(lower-bounds[k,r])))
                means[key] = v['mae']
        print('checked',k,flush=True)
    save('gateaudit_prices_scores',rows)
    print('max difference',max(max(r['error'],r['hindsight_error']) for r in rows),flush=True)
    return means


def analyze(means):
    rows = []
    pairs = [(k,h)for k in PRIMARY for h in OTHERS]+[PRIMARY]
    for tag,groups in (('primary',['new']),('groups',EXAM)):
        prior = {(r['group'],r['first'],r['second']):r for r in table('curve_price_'+tag)}
        tests = []
        for grp in groups:
            names = 'QRST' if grp=='new' else grp
            def scores(key):
                return np.mean([[means[k,r,key]for r in range(20)] for k in names],axis=0)
            for a,b in pairs:
                x,y = scores(a),scores(b)
                tests.append(dict(group=grp,first=a,second=b,ratio=x.mean()/y.mean(),**contrast(y-x)))
        assert len(tests)==len(prior)
        adjust(tests)
        for r in tests:
            p = prior[r['group'],r['first'],r['second']]
            e = max(abs(r[q]-float(p[q])) for q in ('ratio','delta','lo','hi','wins','losses','p','sign'))
            e = max(e,abs(r['p_holm']-float(p['holm'])),abs(r['sign_holm']-float(p['holm_sign'])))
            assert e<1.e-7 and r['result']==int(p['both']),(p,r)
            rows.append(dict(r,error=e))
    save('gateaudit_prices_stats',rows)
    print('checked',len(rows),'max error',max(r['error']for r in rows))


if __name__ == '__main__':
    analyze(replay(calibrate()))
