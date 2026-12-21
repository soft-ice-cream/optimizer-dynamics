"""Fit on other conditions and speeds, then store record risks and diagnostics."""
from rotorx_tangent_data import GRIDS,path,sample,get
from rotorx_tangent_model import *
from rotorx_score import SOURCE,partitions,blank,axis,store,weights_file,infer
def train():
    d=sample('rotor',2,True);v=get('rotor',2)
    design0=design(v,2)
    rows=[];result=[]
    for f in range(24):
        a,b,c=partitions(d,f)
        fitted=fit(select(design0,a),d['target'][a],select(design0,b),d['target'][b])
        result.append(fitted)
        for k,p in fitted.items():
            rows.append(dict(fold=f,method=k,coefficient=p['coefficient'],reg=p['reg'],valid=p['valid'],
                             **{f'b{j}':u for j,u in enumerate(p['feature'])}))
    write('tangent_train',rows)
    return d,result
def additional(out,tag,m,truth,d):
    if tag=='far':
        path=SAVE/f'teach_far_{m}.npz'
        prior=load(path)
        assert np.array_equal(out['ids'],prior['ids'])and np.array_equal(out['records'],prior['notes'])
        assert np.array_equal(out['grid'],prior['grid'])
        out['risk_local_half']=prior['40_hard']
        parts0=[load(CACHE/f'far{m}_{j}.npz')for j in (0,1)]
        z={k:np.concatenate([p[k]for p in parts0],axis=1)for k in parts0[0]}
        new=np.stack([infer(z,load(weights_file('half',seed)))for seed in SOURCE])
        store(out,d,'source_half',abs(new-truth)**2)
    else:
        for split in ('source','local'):
            prior=load(SAVE/f'{tag}{m}_{split}.npz')
            for key in ('records','grid','order','ids','condition','frequency'):assert np.array_equal(out[key],prior[key])
            out['risk_'+split+'_half']=prior['risk_half']
def score_all(tag,m,tr,models):
    data0=sample(tag,m)
    z=get(tag,m);x=design(z,m)
    out=blank(data0,'tangent');out['grid']=np.asarray(GRIDS[tag])
    groups=np.unique(tr['ids'])
    size=z['base'].shape
    pred={k:np.full(size,np.nan+1j*np.nan)for k in models[0]}
    seen=np.zeros(size[0],int)
    for f,name in enumerate(groups):
        sel=data0['ids']==name
        if not np.any(sel):continue
        a,b,c=partitions(tr,f)
        for key in ('source','frequency','condition','note'):
            assert not set(data0[key][sel])&set(tr[key][a|b])
        v=select(x,sel)
        for k,info in models[f].items():pred[k][sel]=predict(v,info)
        seen[sel]+=1
    assert np.all(seen==1)
    pred['base']=z['base']
    assert all(np.isfinite(a).all()and np.max(abs(a))<1.00001 for a in pred.values())
    truth=sample(tag,m,True)['target']
    for k,p in pred.items():store(out,data0,k,abs(p[None]-truth)**2)
    additional(out,tag,m,truth,data0)
    for name in DIRECTIONS:
        delta=direction(z,m,name)
        probe=dict(slope=((truth-z['base'])*delta.conj()).real,length=abs(delta)**2,
                   evidence=score(z,m,name))
        for key,arr in probe.items():
            names,loss=axis(data0['note'],arr[None])
            assert np.array_equal(out['records'],names)
            out[key+'_'+name]=loss[0]
    archive(SAVE/f'tangent_{tag}_{m}.npz',out,True)
    print(tag,m,'saved',flush=True)
if __name__=='__main__':
    tr,models=train()
    for tag in sys.argv[1:]or GRIDS:
        for m in (2,3,4):score_all(tag,m,tr,models)
