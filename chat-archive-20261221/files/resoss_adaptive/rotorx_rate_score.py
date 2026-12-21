"""Score physical time scaling with the same 24 source-fold fits at every duration."""
from rotorx_rate_pre import GRIDS,DURATION,get,sample
from rotorx_rate_model import *
from rotorx_score import partitions,blank,axis,store
POOLED={'wide':('d10','d30'),'even':('d05','d15','d25')}
def split_predictions(d,source):
    seen=np.zeros(len(d['note']),int)
    for fold,group in enumerate(np.unique(source['ids'])):
        sel=d['ids']==group
        if not np.any(sel):continue
        a,b,c=partitions(source,fold)
        for k in ('note','source','condition','frequency'):
            if set(d[k][sel])&set(source[k][a|b]):raise AssertionError((k,group))
        seen[sel]+=1
        yield sel,fold
    if not np.all(seen==1):raise AssertionError('Coverage')
def training():
    tr=sample('rotor',2,True)
    obs=get('rotor',2)
    dirs=terms(obs,2,.2,HORIZONS)
    rows=[];params=[]
    previous={int(r['fold']):float(r['coefficient'])for r in read('tangent_train')if r['method']=='raw_unscaled'}
    for f in range(24):
        a,b,c=partitions(tr,f)
        p=fit_scalar(obs['base'][a],{k:x[a]for k,x in dirs.items()},tr['target'][a])
        assert np.isclose(p['rate'],previous[f],rtol=1.e-10,atol=1.e-13)
        params.append(p)
        for k,q in p.items():
            rows.append(dict(fold=f,held=np.unique(tr['ids'])[f],method=k,q=q,per_second=q/.2 if k=='rate'else''))
    write('rate_train',rows)
    return tr,params
def riskfile(tag,m):return SAVE/f'rate_{tag}_{m}.npz'
def evaluate_one(tag,m,tr,params):
    d=sample(tag,m);z=get(tag,m)
    step=DURATION.get(tag,.2)
    features=terms(z,m,step,GRIDS[tag])
    estimate={k:np.full(z['base'].shape,np.nan+1j*np.nan)for k in (*OTHERS,'rate')}
    for sel,fold in split_predictions(d,tr):
        pred=apply_model(z['base'][sel],{k:a[sel]for k,a in features.items()},params[fold])
        for k,p in pred.items():estimate[k][sel]=p
    if not all(np.isfinite(r).all()and np.max(abs(r))<1.00001 for r in estimate.values()):raise ArithmeticError
    y=sample(tag,m,True)['target']
    out=blank(d,'rate');out['grid']=np.asarray(GRIDS[tag])
    for k,p in estimate.items():store(out,d,k,abs(p[None]-y)**2)
    for key in ('rate','split','reverse','white','constant'):
        a=features[key]
        for label,v in [('moment',((y-z['base'])*a.conj()).real),('square',abs(a)**2)]:
            units,values=axis(d['note'],v[None])
            assert np.array_equal(out['records'],units)
            out[label+'_'+key]=values[0]
    if tag in ('rotor','tail','far','d05'):
        old='short'if tag=='d05'else tag
        before=load(SAVE/f'tangent_{old}_{m}.npz')
        assert np.array_equal(out['records'],before['records'])
        assert np.array_equal(out['risk_base'],before['risk_base'])
        assert np.allclose(out['risk_constant'],before['risk_raw_unscaled'],rtol=1.e-6,atol=1.e-8)
    archive(riskfile(tag,m),out,True)
    print(tag,m,'saved',flush=True)
def check_end(m):
    a=load(riskfile('d20',m));b=load(riskfile('far',m))
    assert np.array_equal(a['records'],b['records'])
    for k,v in a.items():
        if not k.startswith('risk_'):continue
        if not np.allclose(v[:,:,3],b[k][:,:,1],atol=1.e-8,rtol=1.e-7):raise ArithmeticError(k)
def pool(name,m):
    members=POOLED[name]
    d=[load(riskfile(k,m))for k in members]
    reference=d[0]
    result={}
    for key,value in reference.items():
        if key.startswith(('risk_','moment_','square_')):
            result[key]=np.mean([z[key]for z in d],axis=0,dtype=float)
        else:
            assert all(np.array_equal(z[key],value)for z in d)
            result[key]=value
    archive(riskfile(name,m),result,True)
if __name__=='__main__':
    tr,params=training()
    for tag in sys.argv[1:]or GRIDS:
        for m in (2,3,4):evaluate_one(tag,m,tr,params)
    if len(sys.argv)==1:
        for m in (2,3,4):
            check_end(m)
            for key in POOLED:pool(key,m)
