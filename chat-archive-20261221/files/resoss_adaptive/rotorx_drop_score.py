"""One current failed sensor at a time. Archived risks retain sensor-cluster pairing."""
from rotorx_drop_train import *
from rotorx_rate_score import POOLED
def scores(tag,m):return SAVE/f'drop_{tag}_{m}.npz'
def prepared(tag,m):
    d,z=get(tag,m)
    u=build(z)
    pred={k:z[k][None]for k in POOL}
    sample=z['trend']
    tr=read('drop_select_0_1')
    for row in tr:
        name='select_'+row['branch']
        if name not in pred:pred[name]=np.full_like(sample[None],np.nan+1j*np.nan)
    for label in ('basic','full'):pred['ridge_'+label]=np.full_like(sample[None],np.nan+1j*np.nan)
    for k in READOUTS:pred['gate_'+k]=np.full((3,*sample.shape),np.nan+1j*np.nan)
    seen=np.zeros(len(d['ids']),int)
    for f,a,b,sel in fold_rows(d):
        if not sel.any():continue
        for row in tr:
            if int(row['fold'])!=f:continue
            name='select_'+row['branch']
            for t,k in enumerate(('phase','value')):pred[name][0,sel,:,:,t]=z[row[k]][sel,:,:,t]
        v=subset(u,sel)
        for label in ('basic','full'):
            name='ridge_'+label
            pred[name][0,sel]=ridge_apply(v['pred'],load(weights_path(name,f)))
        for k in READOUTS:
            for j,seed in enumerate(replicates(f)):
                model=load(weights_path(k,f,seed))
                assert int(model['fold'])==f and int(model['seed'])==seed
                pred['gate_'+k][j,sel]=neural(v,model)
        seen[sel]+=1
    assert np.all(seen==1)
    for k,value in pred.items():
        if not np.isfinite(value).all()or abs(value[...,0]).max()>1.00001:raise ArithmeticError(k)
    return d,pred
def calculation(tag,m):
    d,pred=prepared(tag,m)
    actual=truth(tag,m)
    assert np.array_equal(actual['note'],d['note'])
    order=np.argsort(d['note'])
    out=dict(ids=d['ids'][order],records=d['note'][order],frequency=d['frequency'][order],
          condition=d['condition'][order],order=m,grid=GRIDS[tag])
    target=np.stack([actual['unit'],actual['normalized']],axis=-1)
    # These normalizers are used for metrics only, after forecasts are fixed.
    power=abs(actual['truth'])**2
    denom=np.full_like(power,np.nan)
    for group in np.unique(d['ids']):
        j=d['ids']==group
        assert j.sum()==50
        denom[j]=np.mean(power[j],axis=0)
    assert np.min(denom)>0.
    energy_scale=actual['scale'][:,:,None]**2/denom
    out['power']=power[order]
    out['normalizer']=energy_scale[order]
    for k,v in pred.items():
        e=abs(v-target)**2
        phase=e[...,0]
        coefficient=e[...,1]
        for label,w in [('risk',phase),('normalized',coefficient),('value',coefficient*energy_scale)]:
            out[label+'_'+k]=w[:,order].mean(2)
    for label,lo,hi in [('cross','band1','clock1'),('within','trend','band1'),
             ('ou','trend','ou4'),('first','band1','projection_first'),('harmonic','band1','projection_harmonic')]:
        a=pred[lo][0];b=pred[hi][0]
        diff=abs(target-a)**2-abs(target-b)**2
        diag=dict(delta=diff,distance=abs(a-b)**2,harm=np.maximum(0.,-diff),gain=np.maximum(0.,diff),
                  hurt=(diff<-1.e-10).astype(float),help=(diff>1.e-10).astype(float))
        for k,w in diag.items():out[f'identity_{label}_{k}']=w[order].mean(1)
    archive(scores(tag,m),out,True)
    print(tag,m,len(pred),flush=True)
def pool(tag,m):
    inputs=[load(scores(k,m))for k in POOLED[tag]]
    out={}
    for k,value in inputs[0].items():
        if k.startswith(('risk_','value_','normalized_','identity_')):
            out[k]=np.mean([u[k]for u in inputs],axis=0,dtype=float)
        elif k not in ('power','normalizer'):
            assert all(np.array_equal(u[k],value)for u in inputs)
            out[k]=value
    archive(scores(tag,m),out,True)
def run(tags):
    for tag in tags:
        for m in (2,3,4):calculation(tag,m)
    for k,v in POOLED.items():
        if set(v)<=set(tags):
            for m in (2,3,4):pool(k,m)
if __name__=='__main__':run(sys.argv[1:]or DEFAULT)
