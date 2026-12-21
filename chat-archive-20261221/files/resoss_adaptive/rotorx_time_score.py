"""Frozen scoring at new target times; trigger signals never enter these evaluators."""
from rotorx_score import *
from rotorx_time_data import records,widths
ARCHIVE_SEEDS=(273,419,991,1357,2371)
def previous(history,ref,m):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ORIG))
    from coordinates import canonical
    from projection import Projection
    from wrapped import Joint
    from nets import Memory
    sys.path.pop(0)
    result={}
    for frame in ('original','shared'):
        p,x,r=canonical(history,ref,m,HORIZONS,which=frame)
        d=old.encode(p,x,gaps=HORIZONS,k=m)
        if frame=='original':
            y=unit(history[:,:,1])
            held=np.broadcast_to(y[:,None,-3:-1],(len(y),len(T),2))
            band=convert(d['cand'])
            matrix=np.concatenate([held,band],axis=-1)
            beta=load(ORIG/'weights'/'ridge.npz')['wide_cv']
            result['wide_cv_clip']=bound(np.sum(matrix*beta[None],axis=-1))[None]
            result['velocity']=(y[:,[-1]]*char(dyn.velocity(y)[:,None]*(T-H+1)))[None]
            result['hold']=np.broadcast_to(y[:,[-1]],ref.shape)[None]
            a=unit(history[:,:,0]);q=y*a.conj()**m
            result['transport']=(q.mean(1)[:,None]*unit(ref)**m)[None]
        batch={key:torch.from_numpy(v)for key,v in d.items()}
        names={'shared_proj':Projection}if frame=='shared'else{'jointgru':Joint,'selection':Memory}
        with torch.inference_mode():
            for key,klass in names.items():
                vals=[]
                for seed in ARCHIVE_SEEDS:
                    src=ORIG/'weights'/f'{key}_{seed}'
                    cfg=json.loads(src.with_suffix('.json').read_text())
                    model=klass(cfg['kind'],cfg['width'])
                    model.load_state_dict({name:torch.from_numpy(p)for name,p in load(src.with_suffix('.npz')).items()})
                    model.eval()
                    vals.append(convert(model(batch).numpy()).astype(np.complex128)*r)
                result[key]=np.stack(vals)
    return result
def audit():
    rows=[]
    for m in (2,3,4):
        d=data('rotor'+str(m),True)
        ids=np.arange(0,len(d['ids']),31)
        old=load(ORIG/'results'/'scores'/('rotor'+str(m)+'_main.npz'))
        z=previous(d['hist'][ids],d['ref'][ids],m)
        bad=d['ref'][ids].copy();bad[:,-1]=0.
        a=previous(d['hist'][ids],bad,m)
        for key,value in z.items():
            err=np.max(abs(old['loss_'+key][:,ids]-abs(value-d['target'][ids])**2))
            leak=np.max(abs(value[:,:,:3]-a[key][:,:,:3]))
            assert max(err,leak)<1.e-5,(m,key,err,leak)
            rows.append(dict(m=m,key=key,loss=err,leak=leak))
    print('Archive inference check',max(r['loss']for r in rows),max(r['leak']for r in rows))
    write('time_model_check',rows)
def prep(tag,m):
    d=records(tag,m,False)
    dest=file(tag+str(m))
    if not dest.exists():
        rows=[]
        for j in parts(len(d['ids']),192):
            # Each history and query is processed independently of all other queries.
            h=d['hist'][j];r=d['ref'][j]
            v=visible(h,r,m)
            v['fine']=predictive(h,r,m,N=2048)['spectral0'].astype(np.complex64)
            rows.append(v)
        archive(dest,mixed(rows))
    oldfile=file(tag+str(m)+'_prev')
    if not oldfile.exists():
        pieces=[previous(d['hist'][j],d['ref'][j],m)for j in parts(len(d['ids']),768)]
        z={key:np.concatenate([v[key]for v in pieces],axis=1)for key in pieces[0]}
        archive(oldfile,z)
def source(tag,m):
    d=records(tag,m,False)
    z=load(file(tag+str(m)))
    out=blank(d,'source')
    out['grid']=np.array(HORIZONS[:widths(tag)])
    preds=load(file(tag+str(m)+'_prev'))
    preds.update(fine=z['fine'][None])
    for j,k in enumerate(SPECS):preds[k]=z['spec'][None,:,:,j]
    preds['stack']=stack_predict(z,get_source_stack())[None]
    for arm in ARMS:
        for j,f in enumerate(FAMILIES):preds[arm+'_'+f]=z[arm][None,:,:,j]
    for key in DEV:
        preds[key]=np.stack([infer(z,load(weights_file(key,s)))for s in SOURCE])
    # There is no access to future target values until all predictions are final.
    truth=records(tag,m,True)['target']
    for k,p in preds.items():store(out,d,k,abs(p[:,:,:widths(tag)]-truth)**2)
    archive(SAVE/(tag+str(m)+'_source.npz'),out,True)
def local_score(tag,m):
    train=data('rotor2',True)
    xt=load(file('rotor2'))
    groups=np.unique(train['ids'])
    d=records(tag,m,False);z=load(file(tag+str(m)))
    pred={k:np.full((1 if k=='stack'else 3,len(d['ids']),len(T)),np.nan+1j*np.nan)for k in LOCAL+('stack',)}
    check=np.zeros(len(d['ids']),int)
    for f,name in enumerate(groups):
        sel=d['ids']==name
        if not np.any(sel):continue
        a,b,c=partitions(train,f)
        assert not set(d['source'][sel]) & set(train['source'][a|b])
        assert not set(d['frequency'][sel]) & set(train['frequency'][a|b])
        assert not set(d['condition'][sel]) & set(train['condition'][a|b])
        row=cut(z,sel)
        pred['stack'][0,sel]=stack_predict(row,get_fold_stack(f,xt,train))
        for key in LOCAL:
            for j,s in enumerate(local_seeds(f)):
                p=load(weights_file(key,s,local_name(f)))
                assert int(p['fold'])==f and int(p['seed'])==s and str(p['key'])==key
                pred[key][j,sel]=infer(row,p)
        check[sel]+=1
    assert np.all(check==1)
    truth=records(tag,m,True)['target']
    out=blank(d,'local')
    out['grid']=np.array(HORIZONS[:widths(tag)])
    for k,p in pred.items():store(out,d,k,abs(p[:,:,:widths(tag)]-truth)**2)
    archive(SAVE/(tag+str(m)+'_local.npz'),out,True)
if __name__=='__main__':
    name=sys.argv[1]
    if name=='prep':audit()
    for tag in ('tail','short'):
        for m in (2,3,4):
            start=time.perf_counter()
            {'source':source,'local':local_score,'prep':prep}[name](tag,m)
            print(name,tag,m,round(time.perf_counter()-start,2),flush=True)
