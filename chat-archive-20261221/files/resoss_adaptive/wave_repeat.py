"""Device sensitivity: rerun every fit that used CPU before comparing any metric."""
import wave_eval as we
from wave_fit import *
DST_EXTRA=ROOT/'wave_extra'
CHECK=ROOT/'wave_extra_scores'
def missing():
    return [(r['case'],int(r['rep']),r['method'])for r in table('wave_training')if r['device']!='cuda']
def location_new(name,j,method):return DST_EXTRA/f'{name}_{j:02d}_{method}.npz'
def readnet(name,j,method,dev):
    f=location_new(name,j,method)
    z=new_model(method,dev)
    with np.load(f,allow_pickle=False) as item:
        z.load_state_dict({k:torch.as_tensor(item[k],device=dev)for k in item.files if k not in ('time','device')})
        assert str(item['device'])=='cuda'
    z.eval()
    return z
def fit(dev):
    assert dev=='cuda'
    DST_EXTRA.mkdir(exist_ok=True)
    for name,j,method in missing():
        f=location_new(name,j,method)
        if f.exists():continue
        i=[a[0] for a in CFG].index(name)
        _,eps,lam,n=CFG[i]
        seed=870000000+1000000*i+30000*j
        law,phys,total=specify(method)
        cadence(dev)
        now=time.perf_counter()
        q=physical(seed+12000,eps,lam,law,dev,total) if phys else ss.generate(seed,eps,lam,law,total)
        mid=time.perf_counter()
        z,y=training(q,method,seed+10000,dev,eps,lam)
        end=time.perf_counter()
        np.savez_compressed(f,device=dev,time=[mid-now,end-mid],**{k:v.cpu().numpy() for k,v in z.state_dict().items()})
        a=readnet(name,j,method,dev)
        with torch.inference_mode():
            t=torch.as_tensor(q.reshape(-1,1,192)[:2048]/STD,device=dev,dtype=torch.float32)
            assert torch.equal(z(t),a(t)) and np.max(abs(a(t)[:128].cpu().numpy()-y))<2.e-5
        print('fit',name,j,method,round(end-mid,2),flush=True)
def get_models(name,dev):
    models={}
    for case,j,key in missing():
        if case==name:models[f'{key}_{j}']=readnet(case,j,key,dev)
        if name!='full' and case=='full' and key=='triple':
            models[f'transfer_{j}']=readnet(case,j,key,dev)
    return models
def generate(dev):
    CHECK.mkdir(exist_ok=True)
    for i,(name,eps,lam,n) in enumerate(CFG):
        models=get_models(name,dev)
        if not models:continue
        for j in range(n*we.M//we.B):
            f=CHECK/f'{name}_{j:02d}.npz'
            if f.exists():continue
            t=time.perf_counter()
            stats=we.evaluate(models,i,j,dev)
            with np.load(we.DIR/f.name,allow_pickle=False) as orig:
                assert str(orig['device'])==dev
                assert abs(stats['group'][:,:,0]-orig['group'][:,:,0]).max()<1.e-10
            np.savez_compressed(f,**stats)
            print('scores',name,j,round(time.perf_counter()-t,2),flush=True)
def augmented(name,n):
    keys,v,u=we.read_case(name,n)
    first=CHECK/f'{name}_00.npz'
    if not first.exists():
        assert not any(case==name or (name!='full'and case=='full'and key=='triple')
                       for case,j,key in missing())
        return keys,v,u
    arrays=[];aucs=[]
    for j in range(n*we.M//we.B):
        with np.load(CHECK/f'{name}_{j:02d}.npz',allow_pickle=False) as item:
            if not j:cols=list(item['keys'])
            assert cols==list(item['keys'])
            arrays.append(item['group']);aucs.append(item['auc'])
    extra=np.concatenate(arrays,axis=1)
    pos=[keys.index(k) for k in cols]
    assert keys[0]==cols[0]=='llr' and abs(extra[:,:,0]-v[:,:,0]).max()<1.e-10
    v[:,:,pos]=extra
    u[pos]=np.mean(aucs,axis=0)
    return keys,v,u
def report():
    we.summary(augmented,prefix='wave_gpu')
    a=table('wave_stats');b=table('wave_gpu_stats')
    changes=[]
    for x,y in zip(a,b,strict=True):
        assert (x['case'],x['key'])==(y['case'],y['key'])
        if x!=y:
            changes.append(dict(case=x['case'],key=x['key'],power=float(y['power'])-float(x['power']),
                false_positive=float(y['false_positive'])-float(x['false_positive']),auc=float(y['auc'])-float(x['auc'])))
    if changes:save('wave_device_effect',changes)
    print('replayed',len(missing()),'changed',len(changes),flush=True)
if __name__=='__main__':
    dev=wave_device()
    fit(dev);generate(dev);report()
