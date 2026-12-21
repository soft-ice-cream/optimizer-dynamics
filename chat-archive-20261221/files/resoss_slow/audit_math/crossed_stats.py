"""Independent paired crossed design. Read saved loss matrices only. Print to stdout."""
from pathlib import Path
import os,csv
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
RES=HERE.parent/'results'
def interval(D):
    R,N=D.shape
    a,b=D.mean(axis=1),D.mean(axis=0)
    avg=a.mean()
    e=D-a[:,None]-b[None]+avg
    va=a.var(ddof=1)/R
    vb=b.var(ddof=1)/N
    vc=np.sum(e*e)/((R-1)*(N-1)*R*N)
    v=va+vb-vc
    assert v>0
    m=t.ppf(.975,R-1)*np.sqrt(v)
    return avg,avg-m,avg+m,int(np.sum(a>0)),np.sqrt(va),np.sqrt(vb),np.sqrt(vc),2*t.sf(abs(avg)/np.sqrt(v),R-1)
def paired_cross_boot(losses,seed,B=6000,chunk=48):
    refs=('plain','cart','fullstep')
    ds=np.stack([losses[k]-losses['orbit'] for k in refs])
    P,R,N=ds.shape
    g=np.random.default_rng(seed)
    boot=[]
    for j in range(0,B,chunk):
        k=min(chunk,B-j)
        rows=g.multinomial(R,np.full(R,1./R),size=k)/R
        cols=g.integers(N,size=(k,N),dtype=np.int32)
        cols+=N*np.arange(k,dtype=np.int32)[:,None]
        weights=np.bincount(cols.ravel(),minlength=k*N).reshape(k,N)/N
        # Matched resampling of row and column IDs across all methods.
        scores=(weights@ds.reshape(P*R,N).T).reshape(k,P,R)
        boot.append(np.einsum('kr,kpr->kp',rows,scores))
    for name,(lo,hi) in zip(refs,np.quantile(np.concatenate(boot,axis=0),[.025,.975],axis=0).T):
        print('cross bootstrap orbit vs',name,lo,hi)
def records(size,tag,arch,n):
    p=RES/f'control_{size}_{tag}_{arch}_{n}.npz'
    with np.load(p,allow_pickle=False) as f:
        losses={k:f['loss_'+k].astype(float) for k in f['methods']}
        for k,x in losses.items():
            assert np.isfinite(x).all() and (x>=0).all()
            assert np.max(abs(x.mean(1)-f['lag_'+k].mean(1)))<5.e-6
        groups=dict(all=np.ones(x.shape[1],bool),coupled=f['nonlinear'],uncoupled=~f['nonlinear'],
                   shared=f['shared'],separate=~f['shared'])
    rows=list(csv.DictReader((RES/f'training_{size}_runs.csv').open(encoding='utf-8-sig')))
    sub=[q for q in rows if q['tag']==tag and q['arch']==arch and int(q['n'])==n]
    err=max(abs(losses[q['method']][int(q['rep'])].mean()-float(q['mse'])) for q in sub)
    assert len(sub)==x.shape[0]*len(losses) and err<1.e-6
    print(size,tag,arch,n,x.shape,'max_error',err)
    labels=['plain','cv','orbit','cart','step','fullstep','mean','twice','orbitmean']
    print('MSE',' '.join('%s=%.8f'%(k,losses[k].mean()) for k in labels if k in losses))
    comparisons=[(m,'plain') for m in labels[1:]]+[(m,k) for m in ['orbit','step'] for k in ['cart','fullstep','mean','cv','twice','orbitmean']]+[('step','orbit'),('cv','mean')]
    out={}
    for m,k in comparisons:
        if m not in losses or k not in losses:continue
        v=interval(losses[k]-losses[m])
        out[(m,k)]=v
        print('%-10s vs %-10s %+.7f [%+.7f,%+.7f] wins=%d SE %.7f %.7f %.7f p %.6g'%((m,k)+v))
    if n==256 and arch=='affine':
        comp=list(csv.DictReader((RES/f'training_{size}_contrasts.csv').open(encoding='utf-8-sig')))
        cin=[q for q in comp if q['tag']==tag and q['arch']==arch and int(q['n'])==n and (q['method'],q['baseline']) in out]
        for row in cin:
            result=out[(row['method'],row['baseline'])]
            assert abs(result[0]-float(row['gain']))<1.e-9
            assert abs(result[4]-float(row['se_train']))<1.e-9
            assert abs(result[5]-float(row['se_test']))<1.e-9
        paired_cross_boot(losses,137717 if tag=='test' else 137727)
        for name,mask in groups.items():
            if name=='all':continue
            d=(losses['cart']-losses['orbit'])[:,mask]
            print(name,mask.sum(),'orbit/cart',np.round(interval(d)[:3],7))
    return out
if __name__=='__main__':
    pvals=[]
    for tag in ['test','stress']:
        res=records('main',tag,'affine',256)
        pvals.extend((res['orbit',k][-1],tag,k) for k in ('cart','fullstep'))
    adj=0.
    for i,(p,tag,k) in enumerate(sorted(pvals)):
        adj=max(adj,min(1.,p*(len(pvals)-i)))
        print('Holm orbit vs',tag,k,p,adj)
    for tag in ['test','stress']:
        records('main',tag,'nonlinear',256)
        records('main',tag,'affine',1024)
        records('large',tag,'affine',8192)
