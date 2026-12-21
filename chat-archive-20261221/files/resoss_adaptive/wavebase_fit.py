"""Fixed five-resolution controls. Development sees only I through N.
Run with python -B wavebase_fit.py from the experiment directory.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import time
import wave_report as w
import numpy as np
from numba import njit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn import __version__ as skl_version

SEED=4239000000
NAMES={f'{label}_{feature}_{n}':(label,feature,n)
       for n in (512,12288) for label in ('real','field') for feature in ('slow','spectrum')}
POLICIES=list(NAMES)+['geom']
POWERS=(0.,.1,.2,.35,.5)
PATH=w.ROOT/'wavebase_forest.npz'
assert len(POLICIES)==9 and list(w.TRAIN_KEYS)==list('IJKLMN')
assert np.array_equal(w.LEVELS,[11,21,41,81,161]) and w.BATCH==512
assert np.array_equal(w.UNIT,[0,1,3,7,15])

def dataset():
    train=[]
    dev=[]
    seen=set()
    for k in w.TRAIN_KEYS:
        for r in range(6):
            a=w.bundle(k,r)
            s=w.source(k,r)
            assert s not in seen
            seen.add(s)
            assert a['C'].shape==(512,16) and a['error'].shape==(512,5)
            if r<4:
                b=w.load(w.teacher_file(k,r))
                assert int(b['seed'])==s and np.array_equal(a['X'],b['X'])
                assert b['H'].shape==(512,4,3)
                train.append(dict(X=a['X'],C=a['C'],real=abs(a['error'][:,:4]),field=b['H'][:,:,0]))
            else:
                dev.append((k,r,dict(X=a['X'],C=a['C']),abs(a['error'])))
    assert len(dev)==12 and len(train)==24
    assert w.PERMUTATION==4130000000
    ix=np.random.default_rng(w.PERMUTATION).permutation(12288)
    return {key:np.concatenate([a[key]for a in train])[ix] for key in train[0]},dev

@njit
def evaluate(X,roots,cols,split,left,right,val):
    n=X.shape[0]
    out=np.zeros((n,4))
    for root in roots:
        for i in range(n):
            j=root
            while left[j]>=0:
                j=left[j] if X[i,cols[j]]<=split[j] else right[j]
            for k in range(4):
                out[i,k]+=val[-left[j]-1,k]
    return out/len(roots)

def export(forest):
    idx=0
    leaf=0
    result={k:[]for k in ('roots','cols','split','left','right','val')}
    for tr in forest.estimators_:
        t=tr.tree_
        result['roots'].append(idx)
        result['cols'].append(t.feature.astype(np.int16))
        result['split'].append(t.threshold)
        l=t.children_left.copy()
        r=t.children_right.copy()
        terminal=l<0
        l[~terminal]+=idx
        r[~terminal]+=idx
        l[terminal]=-1-leaf-np.arange(terminal.sum())
        leaf+=terminal.sum()
        result['left'].append(l.astype(np.int32))
        result['right'].append(r.astype(np.int32))
        result['val'].append(t.value[terminal,:,0])
        idx+=len(l)
    return {k:np.array(v,dtype=np.int32)if k=='roots'else np.concatenate(v)for k,v in result.items()}

def natural(X,u):
    # sklearn's tree prediction path converts the input to float32 before thresholding.
    h=evaluate(np.ascontiguousarray(X,dtype=np.float32),u['roots'],u['cols'],u['split'],
               u['left'],u['right'],u['val'])
    return h*u['scale']+u['mu']

def fit(X,y,p,check):
    g=np.log(y+1.e-9) if p==0. else y**p
    mu=g.mean(0)
    scale=g.std(0)
    assert (scale>0.).all()
    model=ExtraTreesRegressor(n_estimators=48,max_depth=11,min_samples_leaf=2,
        max_features=.8,n_jobs=1,random_state=SEED,bootstrap=False)
    model.fit(X,(g-mu)/scale)
    u=export(model)
    u.update(scale=scale,mu=mu,power=p)
    mismatch=np.max(abs(natural(check,u)-(model.predict(check)*scale+mu)))
    assert mismatch<1.e-10
    return u,mismatch

def costs(a,name,u):
    if name=='geom':
        c=a['C']
        q=np.clip((c[:,8:9]-3.5)/1.3,0.,1.)**2
        j=np.arange(4)
        z=c[:,4:5]*((1.-q)*2.**(-9.*j)+q*2.**(-float(u['power'])*j))
    else:
        h=natural(w.inputs(a,NAMES[name][1]),u)
        p=float(u['power'])
        z=np.exp(np.clip(h,-25.,4.)) if p==0. else np.maximum(h,0.)**(1./p)
    assert z.shape==(512,4) and np.isfinite(z).all() and (z>=0.).all()
    return np.column_stack((z,np.zeros(len(z))))

def choose(X,C,name,u):
    a={'X':X,'C':C}
    j,val=w.optimal(costs(a,name,u),w.UNIT,512)
    assert w.UNIT[j].sum()==512 and w.LEVELS[j].sum()==10752 and np.isfinite(val)
    return j

def assess(dev,name,u):
    result=[]
    counts=[]
    for _,_,a,y in dev:
        j=choose(a['X'],a['C'],name,u)
        result.append(y[np.arange(512),j])
        counts.append(np.bincount(j,minlength=5))
    z=np.stack(result)
    return dict(val_mae=z.mean(),val_max=z.max(),val_over=(z>.01).mean(),
                **{f'M{n}':c for n,c in zip(w.LEVELS,np.mean(counts,axis=0))})

def models():
    with np.load(PATH,allow_pickle=False) as h:
        items={key:h[key]for key in h.files}
    return {name:{k[len(name)+2:]:v for k,v in items.items() if k.startswith(name+'__')}
            for name in POLICIES}

def train_all():
    train,dev=dataset()
    allrows=[]
    selected=[]
    keep={}
    for name in POLICIES:
        best=None
        if name=='geom':
            candidates=(.5,1.,1.5,2.,2.5)
            label,feature,n='formula','spectrum',0
        else:
            label,feature,n=NAMES[name]
            X=w.inputs(train,feature)[:n]
            check=np.vstack([w.inputs(a,feature) for _,_,a,_ in dev])
            targets=train[label][:n]
            candidates=POWERS if label=='real' else (.2,)
        for p in candidates:
            start=time.perf_counter()
            if name=='geom':
                u,mismatch={'power':p},0.
            else:
                u,mismatch=fit(X,targets,p,check)
            elapsed=time.perf_counter()-start
            record=dict(name=name,train=n,feature=feature,label=label,power=p,seed=SEED,
                        trees=0 if name=='geom' else len(u['roots']),
                        nodes=0 if name=='geom' else len(u['left']),check=mismatch,
                        train_export_check_s=elapsed,sklearn=skl_version,**assess(dev,name,u))
            allrows.append(record)
            if best is None or record['val_mae']<best['val_mae']:
                best=record
                chosen=u
        selected.append(best)
        keep.update({name+'__'+k:v for k,v in chosen.items()})
        print(name,best['power'],round(best['val_mae'],8),best['nodes'],flush=True)
    assert len(allrows)==29 and len(selected)==9
    np.savez_compressed(PATH,**keep)
    assert PATH.stat().st_size < 39000000
    frozen=models()
    for row in selected:
        name=row['name']
        assert assess(dev,name,frozen[name])['val_mae']==row['val_mae']
    w.save('wavebase_dev',allrows)
    w.save('wavebase_selected',selected)
    print('verified',PATH.stat().st_size,'bytes',flush=True)

if __name__=='__main__':
    train_all()
