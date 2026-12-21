"""Retest the path directions after learning the residual-speed distribution."""
from rotorx_prior_training import get_train
from rotorx_prior_data import get as prior_features
from rotorx_rate_score import *
CONTROL=OTHERS+('uniform','uniform_rate','uniform_white_rate','broad','bridge')
def functions(z,m,step,grid):
    x=terms(z,m,step,grid)
    r=step/.2
    s=combine(z,'speed',m)
    x['broad']=s*(H-1+np.asarray(grid))*r**2
    x['bridge']=x['rate']-s*r
    return x
def fit_all():
    tr=sample('rotor',2,True)
    rows=[];params=[]
    for f in range(24):
        z,a=get_train(tr,f)
        x=functions(z,2,.2,HORIZONS)
        p=fit_scalar(z['base'],x,tr['target'][a])
        params.append(p)
        for k,q in p.items():
            rows.append(dict(fold=f,held=np.unique(tr['ids'])[f],method=k,q=q,per_second=q/.2 if k=='rate'else''))
    write('prior_train',rows)
    return tr,params
def output(tag,m):return SAVE/f'prior_{tag}_{m}.npz'
def evaluate_prior(tag,m,tr,params):
    d=sample(tag,m)
    z=prior_features(tag,m)
    features=functions(z,m,DURATION.get(tag,.2),GRIDS[tag])
    estimate={k:np.full(z['base'].shape,np.nan+1j*np.nan)for k in (*features,'base')}
    for sel,fold in split_predictions(d,tr):
        pred=apply_model(z['base'][sel],{k:a[sel]for k,a in features.items()},params[fold])
        for k,p in pred.items():estimate[k][sel]=p
    if not all(np.isfinite(r).all()and np.max(abs(r))<1.00001 for r in estimate.values()):raise ArithmeticError
    y=sample(tag,m,True)['target']
    out=blank(d,'prior');out['grid']=np.asarray(GRIDS[tag])
    for k,p in estimate.items():store(out,d,k,abs(p[None]-y)**2)
    uniform=load(riskfile(tag,m))
    for k in ('records','grid','order','ids','condition','frequency'):
        assert np.array_equal(out[k],uniform[k])
    for k,v in [('uniform','base'),('uniform_rate','rate'),('uniform_white_rate','white_rate')]:
        out['risk_'+k]=uniform['risk_'+v]
    for key in ('rate','split','reverse','white','constant','broad','bridge'):
        a=features[key]
        for label,v in [('moment',((y-z['base'])*a.conj()).real),('square',abs(a)**2)]:
            units,values=axis(d['note'],v[None])
            assert np.array_equal(units,out['records'])
            out[label+'_'+key]=values[0]
    archive(output(tag,m),out,True)
    print(tag,m,'saved',flush=True)
def pool_files(name,m):
    d=[load(output(k,m))for k in POOLED[name]]
    out={}
    for k,v in d[0].items():
        if k.startswith(('risk_','moment_','square_')):
            out[k]=np.mean([a[k]for a in d],axis=0,dtype=float)
        else:
            assert all(np.array_equal(a[k],v)for a in d)
            out[k]=v
    archive(output(name,m),out,True)
if __name__=='__main__':
    tr,params=fit_all()
    for tag in GRIDS:
        for m in (2,3,4):evaluate_prior(tag,m,tr,params)
    for m in (2,3,4):
        end=load(output('d20',m));far=load(output('far',m))
        for k,v in end.items():
            if k.startswith('risk_'):assert np.allclose(v[:,:,3],far[k][:,:,1],atol=1.e-8,rtol=1.e-7)
        for tag in POOLED:pool_files(tag,m)
