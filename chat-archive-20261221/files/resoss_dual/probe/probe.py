"""Frozen auxiliary-only hidden-regime probes. No target observations in the gap."""
import os
for group in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[group]='1'
from pathlib import Path
from hashlib import sha256
import json, csv, sys
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent/'work'
TESTS=('nodetest0','nodetest1','test0','test1','test2')
TIMES=(8,24,48,96)
OBS=('single','dup','dual')
POS=(0.,.03,.10,.25,.50,1.)
GROUPS={'endpoints':POS,'current':(0.,),'mirror':(0.,.5,1.)}
FLOOR=.01
VISIBLE=('a','pre','w','dup')

def read(name):
    assert name in ('learn0','learn1',*TESTS)
    with np.load(WORK/f'{name}.npz') as f:
        obs={k:f[k] for k in (*VISIBLE,'pos')}
    with np.load(WORK/f'truth_{name}.npz') as f:
        labels={k:f[k] for k in ('cut','mirror')}
    return obs,labels

def key(task,p):
    return f'{task}_{round(p*100):03d}'

def subsets(obs,labels):
    for task,P in GROUPS.items():
        for p in P:
            mask=obs['pos']==p
            if task=='endpoints':mask&=np.isin(labels['cut'],[0,96])
            if not mask.any():continue
            ids=np.flatnonzero(mask)
            x={k:obs[k][ids] for k in VISIBLE}
            y=np.column_stack([labels['mirror'][ids] if task=='mirror' else
                               labels['cut'][ids]<t for t in TIMES])
            yield task,p,x,y

def features(meas,t,source):
    assert t in TIMES and source in OBS
    a=meas['a']
    cols=[a[:,80:96],meas['pre'][:,-16:],a[:,96:96+t]]
    if source!='single':cols.append(meas['dup' if source=='dup' else 'w'][:,:t])
    z=np.column_stack(cols)
    assert z.shape[1]==32+t*(1 if source=='single' else 2)
    return z

def fit_one(x,y):
    def prior(z):
        c=z.T@z/len(z)+FLOOR*np.eye(z.shape[1])
        sign,ld=np.linalg.slogdet(c)
        assert sign>0
        return np.linalg.inv(c),ld
    p0,b0=prior(x[~y]);p1,b1=prior(x[y])
    q=.5*(p0-p1)
    return np.r_[.5*(b0-b1),q[np.triu_indices(len(q))]]

def score(meas,t,source,bank,task,p):
    v=features(meas,t,source)
    packed=bank[f'{key(task,p)}_{t}_{source}']
    q=np.zeros((v.shape[1],)*2)
    ij=np.triu_indices(len(q))
    q[ij]=packed[1:]
    q[(ij[1],ij[0])]=packed[1:]
    return (packed[0]+np.einsum('ij,ij->i',v@q,v)).astype(np.float32)

def save_csv(name,rows):
    with (ROOT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def lock():
    return {s:sha256((ROOT/s).read_bytes()).hexdigest() for s in
            ('protocol.md','probe.py','weights.npz','training.csv')}

def check():
    if json.loads((ROOT/'lock.json').read_text(encoding='utf8'))!=lock():
        raise ValueError('Saved configuration or weights changed')

def train():
    pair=[read('learn'+str(i)) for i in range(2)]
    obs,labels=[{k:np.concatenate([a[j][k] for a in pair]) for k in pair[0][j]} for j in (0,1)]
    del pair
    model={};rows=[]
    for task,p,x,y in subsets(obs,labels):
        for j,t in enumerate(TIMES):
            rows.append(dict(task=task,pos=p,prefix=t,n=len(y),positive=y[:,j].sum(),negative=(~y[:,j]).sum()))
            for source in OBS:
                model[f'{key(task,p)}_{t}_{source}']=fit_one(features(x,t,source),y[:,j])
    np.savez_compressed(ROOT/'weights.npz',**model)
    save_csv('training.csv',rows)
    (ROOT/'lock.json').write_text(json.dumps(lock(),indent=2),encoding='utf8')
    print('Locked',len(model),'quadratic classifiers',flush=True)

def projections(y,s):
    # Paired DeLong placements: P(score positive > score negative) plus half of ties.
    def ranks(query,other):
        other=np.sort(other)
        return (np.searchsorted(other,query,'left')+np.searchsorted(other,query,'right'))/(2.*len(other))
    a=s[y];b=s[~y]
    return ranks(a,b),1.-ranks(b,a)

def auc_summary(task,p,t,name,y,s):
    v1,v0=[np.column_stack(q) for q in zip(*[projections(y,col) for col in s.T])]
    np.testing.assert_allclose(v1.mean(0),v0.mean(0),atol=1.e-10)
    row=dict(split=name,task=task,pos=p,prefix=t,n=len(y),positive=int(y.sum()),negative=int((~y).sum()))
    for k,m in zip((*OBS,'dual_minus_single','dual_minus_dup'),np.vstack((np.eye(3),[-1.,0.,1.],[0.,-1.,1.]))):
        a,b=v1@m,v0@m
        mean=a.mean()
        width=1.95996398454*np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
        row[k]=mean
        row[k+'_lo']=max(0. if k in OBS else -1.,mean-width);row[k+'_hi']=min(1.,mean+width)
    return row

def test():
    check()
    with np.load(ROOT/'weights.npz') as f:bank=dict(f)
    rows=[];samples={};record={}
    for name in TESTS:
        obs,labels=read(name)
        for task,p,x,y in subsets(obs,labels):
            k=name+'_'+key(task,p)
            record[k+'_label']=y
            assert 2*len(y)<65536
            for c,f in x.items():samples[k+'_'+c]=f[:4]
            values=[]
            for j,t in enumerate(TIMES):
                s=np.column_stack([score(x,t,o,bank,task,p) for o in OBS])
                assert np.isfinite(s).all()
                r=auc_summary(task,p,t,name,y[:,j],s)
                rows.append(r)
                # Twice the averaged ranks preserve each row's ties and exact ordering.
                record[f'{k}_{t}']=(2*rankdata(s,axis=0,method='average')).astype(np.uint16)
                values.append(s[:4])
                if name.startswith('node') and t==96:
                    print(name,task,r['n'],*[round(r[a],4) for a in OBS],flush=True)
            samples[k+'_scores']=np.stack(values,axis=1)
        del obs,labels
    save_csv('aucs.csv',rows)
    np.savez_compressed(ROOT/'ranks.npz',**record)
    np.savez_compressed(ROOT/'examples.npz',**samples)

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('train','test'):
        raise ValueError('Use python probe.py train, then python probe.py test')
    (train if sys.argv[1]=='train' else test)()
