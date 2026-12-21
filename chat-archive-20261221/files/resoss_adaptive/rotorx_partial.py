"""Paired tests of common phase effects outside specified nuisance spans."""
from rotorx_prior_training import get_train
from rotorx_prior_data import get
from rotorx_rate_pre import GRIDS,DURATION,sample
from rotorx_rate_score import split_predictions,POOLED
from rotorx_rate_model import *
from rotorx_score import blank,axis,store
KINDS=('brown','jitter')
LEVELS=('marginal','cross','adjust')
def scenarios():
    return [(f'{kind}_{level}',kind,level)for kind in KINDS for level in LEVELS]
def features(z,m,step,grid,kind,level):
    other=KINDS[1-KINDS.index(kind)]
    dt=step/.2
    def triple(k):
        return [z[k+'_gx']*dt,m*m*z[k+'_gy']*dt,m*z[k+'_gc']*dt]
    a=triple(kind)
    base=a[:2]
    if level in ('cross','adjust'):base.extend(triple(other))
    if level=='adjust':
        v=z['base']
        speed=(H-1+np.asarray(grid))*combine(z,'speed',m)*dt**2
        base.extend([speed,v*(1.-abs(v)**2),v,z['precision'],z['temperature']])
    return np.stack(base,axis=-1),sum(a)
def magnitude(x):return float(np.mean(abs(x)**2))
def inner(x,y):return float(np.mean((x.conj()*y).real))
def train(z,y,kind,level):
    b,g=features(z,2,.2,HORIZONS,kind,level)
    B=b.reshape(-1,b.shape[-1])
    scale=np.sqrt(np.mean(abs(B)**2,axis=0)).clip(1.e-12)
    design=B/scale
    targets=np.column_stack([g.ravel(),(y-z['base']).ravel()])
    x=np.vstack([design.real,design.imag]);v=np.vstack([targets.real,targets.imag])
    c,_,rank,s=np.linalg.lstsq(x,v,rcond=1.e-10)
    residual=v-x@c
    defect=np.max(abs(x.T@residual))/len(x)
    if defect>1.e-8:raise ArithmeticError(defect)
    alpha,beta=(c/scale[:,None]).T
    d=g-b@alpha
    error=y-z['base']-b@beta
    q=inner(d,error)/max(magnitude(d),1.e-15)
    positive=max(0.,q)
    # Explicitly verify the unconstrained joint least-squares identity.
    unit=np.sqrt(magnitude(g))
    joint=np.column_stack([x,v[:,0]/unit])
    coef=np.linalg.lstsq(joint,v[:,1],rcond=1.e-10)[0]
    check=np.max(abs((joint@coef)-((x@c[:,1])+q*residual[:,0])))
    if check>1.e-7:raise ArithmeticError((kind,level,check))
    return (alpha,beta,positive),dict(rank=rank,columns=x.shape[1],condition=s[0]/s[-1],
                         q=q,positive=positive,ratio=magnitude(d)/magnitude(g),error=defect,fwl=check)
def training():
    tr=sample('rotor',2,True)
    models=[]
    rows=[]
    for f in range(24):
        z,a=get_train(tr,f)
        local={}
        for key,kind,level in scenarios():
            local[key],diag=train(z,tr['target'][a],kind,level)
            rows.append(dict(fold=f,key=key,**diag))
        models.append(local)
    write('partial_train',rows)
    return tr,models
def destination(tag,m):return SAVE/f'partial_{tag}_{m}.npz'
def evaluate_case(tag,m,tr,models):
    d=sample(tag,m);z=get(tag,m)
    step=DURATION.get(tag,.2)
    out=blank(d,'partial')
    out['grid']=np.asarray(GRIDS[tag])
    # The truth only enters the risk block after each paired prediction.
    forecasts={}
    for key,kind,level in scenarios():
        b,g=features(z,m,step,GRIDS[tag],kind,level)
        null=np.full(g.shape,np.nan+1j*np.nan)
        full=np.full(g.shape,np.nan+1j*np.nan)
        rest=np.full(g.shape,np.nan+1j*np.nan)
        for idx,f in split_predictions(d,tr):
            a,beta,q=models[f][key]
            null[idx]=z['base'][idx]+b[idx]@beta
            rest[idx]=g[idx]-b[idx]@a
            full[idx]=null[idx]+q*rest[idx]
        assert np.isfinite(full).all()and np.isfinite(rest).all()
        forecasts[key]=(null,full,g,rest)
    y=sample(tag,m,True)['target']
    for key,(null,full,g,rest)in forecasts.items():
        for stage,pred in [('without',null),('with',full)]:
            loss=abs(bound(pred)-y)**2
            store(out,d,key+'_'+stage,loss[None])
        diag=dict(delta=np.mean(abs(null-y)**2-abs(full-y)**2,axis=1),
                  energy=np.mean(abs(g)**2,axis=1),residue=np.mean(abs(rest)**2,axis=1),
                  slope=np.mean((rest.conj()*(y-null)).real,axis=1))
        for label,x in diag.items():
            rec,a=axis(d['note'],x[None,:,None])
            assert np.array_equal(out['records'],rec)
            out[label+'_'+key]=a[0,:,0]
    archive(destination(tag,m),out,True)
def run():
    tr,models=training()
    for m in (2,3,4):
        for tag in GRIDS:
            evaluate_case(tag,m,tr,models)
            print(tag,m,'scores',flush=True)
        for label,sets in POOLED.items():
            z=[load(destination(tag,m))for tag in sets]
            out={}
            for k,v in z[0].items():
                if k.startswith(('risk_','delta_','energy_','residue_','slope_')):
                    out[k]=np.mean([p[k]for p in z],axis=0,dtype=float)
                else:
                    assert all(np.array_equal(v,p[k])for p in z)
                    out[k]=v
            archive(destination(label,m),out,True)
if __name__=='__main__':run()
