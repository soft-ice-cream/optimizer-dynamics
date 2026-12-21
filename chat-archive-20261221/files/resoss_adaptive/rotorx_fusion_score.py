"""Held-out sensor risks. Current targets enter only after prediction."""
from rotorx_fusion_train import *
from rotorx_rate_score import POOLED
def file(tag,m):return SAVE/f'fusion_{tag}_{m}.npz'
def prepare(tag,m):
    d,u,fixed,terms=assemble(tag,m)
    predictions={k:v[None]for k,v in fixed.items()if k!='finite_static'}
    tr=read('fusion_coefs_0_1');simple=read('fusion_simple_0_1')
    template=fixed['ridge_integral']
    def blank(reps=1):return np.full((reps,*template.shape),np.nan+1j*np.nan)
    for key in terms:predictions[key]=blank()
    for k in READOUTS:
        predictions['linear_'+k]=blank()
        predictions['gate_'+k]=blank(3)
    for k in ('static','all','clock','jitter'):predictions['choose_'+k]=blank()
    seen=np.zeros(len(d['ids']),int)
    for f,a,b,sel in fold_rows(d):
        if not sel.any():continue
        for row in tr:
            if int(row['fold'])!=f:continue
            key=row['key'];x,dot=terms[key]
            coef=np.array([float(row['phase']),float(row['value'])])
            z=x[sel]+coef*dot[sel]
            z[...,0]=bound(z[...,0])
            predictions[key][0,sel]=z
        for row in simple:
            if int(row['fold'])!=f:continue
            key='choose_'+row['key']
            for j,label in enumerate(('phase','value')):
                predictions[key][0,sel,:,:,j]=fixed[row[label]][sel,:,:,j]
        v=subset(u,sel)
        for k in READOUTS:
            p,mask=candidate(v,k)
            predictions['linear_'+k][0,sel]=drop.ridge_apply(p,load(weights_path('linear_'+k,f)))
            for i,seed in enumerate(replicates(f)):
                model=load(weights_path(k,f,seed))
                if (int(model['seed']),int(model['fold']),str(model['key']))!=(seed,f,k):raise ValueError
                predictions['gate_'+k][i,sel]=predict(v,model)
        seen[sel]+=1
    assert np.all(seen==1)
    for k,v in predictions.items():
        if not np.isfinite(v).all()or abs(v[...,0]).max()>1.00001:raise ArithmeticError(k)
    return d,predictions
def score(tag,m):
    start=time.perf_counter()
    d,models=prepare(tag,m)
    obs=truth(tag,m)
    ref=load(SAVE/f'drop_{tag}_{m}.npz')
    assert np.array_equal(obs['note'],d['note'])
    order=np.argsort(d['note'])
    assert np.array_equal(ref['records'],obs['note'][order])
    assert np.array_equal(ref['ids'],d['ids'][order])
    out={k:ref[k]for k in ('ids','records','grid','condition','frequency','order')}
    norm=ref['normalizer']
    for key,v in models.items():
        phase=abs(v[...,0]-obs['unit'])**2
        value=abs(v[...,1]-obs['normalized'])**2
        out['risk_'+key]=phase[:,order].mean(2)
        out['normalized_'+key]=value[:,order].mean(2)
        out['value_'+key]=(value[:,order]*norm).mean(2)
    match=[]
    for k in ('risk','normalized','value'):
        for key in ('gate_basic','gate_clock','gate_full','gate_direct','ridge_basic','ridge_full','select_all','clock2'):
            out[k+'_old_'+key]=ref[k+'_'+key]
        for a,b in [('plain_static','trend'),('plain_clock','clock1'),('ridge_static','reg2')]:
            error=abs(out[k+'_'+a]-ref[k+'_'+b])
            err=(error/(1.+abs(ref[k+'_'+b]))).max()
            if err>3.e-6:raise ArithmeticError((a,k,err))
            match.append(dict(tag=tag,m=m,metric=k,key=a,other=b,maximum=error.max(),scaled=err))
    archive(file(tag,m),out,True)
    print(tag,m,len(models),round(time.perf_counter()-start,2),max(r['scaled']for r in match),flush=True)
    return match
def pool(tag,m):
    v=[load(file(k,m))for k in POOLED[tag]]
    out={}
    for k,a in v[0].items():
        if k.startswith(('risk_','value_','normalized_')):
            out[k]=np.mean([z[k]for z in v],axis=0,dtype=float)
        else:
            assert all(np.array_equal(z[k],a)for z in v)
            out[k]=a
    archive(file(tag,m),out,True)
def run(tags):
    log=[]
    for tag in tags:
        for m in (2,3,4):log.extend(score(tag,m))
    for tag,items in POOLED.items():
        if set(items)<=set(tags):
            for m in (2,3,4):pool(tag,m)
    if set(tags)==set(TEST):write('fusion_replay',log)
if __name__=='__main__':run(sys.argv[1:]or TEST)
