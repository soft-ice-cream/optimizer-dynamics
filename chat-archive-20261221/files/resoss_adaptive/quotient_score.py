"""One-step estimation from marginal scores, calibrated on training labels."""
from quotient_data import *
QNAMES=['score','project_full','project_micro','project_microphase','along_microphase','normal_microphase',
        'normal','project_mixed','joint_microphase','joint_full']
def candidates(a,p,d):
    val=projection_terms(a,p,d)
    return {k:val[k]for k in QNAMES}
def mapping(p,d):
    return projection(p['tng'])if d.nu>0. else np.broadcast_to(np.eye(4),(len(p['tng']),4,4))
def decision(q,d,s,n=8192):
    b=q['test'];a=q['train']
    u=simple(a,b,n,QNAMES,.03)
    return u
def modelfile(m,i):return ROOT/'quotient_cache'/f'weights_{m}_{i}.npz'
def protocols():
    return [(m,i)for i in (2,6,11,0,1,15,7,10,12,13,14,3,4,5,8,9)for m in (2,3,1)if file(m,i).exists()]
def make(first=0,last=100):
    import torch
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(),flush=True)
    tic=time.perf_counter()
    for m,i in protocols()[first:last]:
        if modelfile(m,i).exists():continue
        q=load(file(m,i));a=q['train'];b=q['test'];d=design(m,i)
        p=load(cache(m,i))
        a.update(candidates(a,p,d))
        models={}
        for cfg in (Config(n=8192,steps=200,width=48,l2=.15),Config(n=8192,steps=80,width=48,l2=.15)):
            w,y=training(a,b,cfg,QNAMES,init(m,i)+45990)
            models.update({f'{k}_{cfg.steps}':v for k,v in w.items()})
        dump(modelfile(m,i),models)
        print(m,i,round(time.perf_counter()-tic,2),flush=True)
def evalset(a,b,d,p,w):
    v={k:evaluate(b['feature'],x)for k,x in w.items()}
    out=dict(anchor=np.zeros_like(b['raw']))
    out.update({k:y for k,y in v.items()if k.endswith('_200')})
    a.update(candidates(a,p,d))
    r=simple(a,b,8192,QNAMES,.03)
    for k in ('project_microphase','project_full','joint_microphase'):
        out[k+'_80']=v[k+'_80']
        out[k+'_R']=r[k]
    for k in ('normal','score','along_microphase'):
        out[k+'_small']=.15*v[k+'_80']
    # A held-out comparison learns a shrinkage coefficient from an independent split later.
    return out
def dev(worker,total,lim=2048,first=0,last=100):
    rows=[];tic=time.perf_counter()
    for j,(m,i)in enumerate(protocols()):
        if j%total!=worker or j<first or j>=last:continue
        if not modelfile(m,i).exists():continue
        q=load(file(m,i));a=q['train'];b={k:v[:lim]for k,v in q['test'].items()}
        p=load(cache(m,i));w=load(modelfile(m,i));d=design(m,i)
        v=evalset(a,b,d,p,w)
        keys,raw,c=score(b,d,v,size=mesh(d),radius=9.,base=False)
        ll=guarded(raw,b['end'])
        r=[]
        for l,k in enumerate(keys):
            x=ll[:,:,l].mean(1)-ll[:,:,0].mean(1)
            r.append(dict(m=m,i=i,key=k,n=len(b['z']),gain=x.mean(),std=x.std(ddof=1)/np.sqrt(len(x)),
                raw=(raw[:,:,l]-raw[:,:,0]).mean(),clip=c[:,l].mean(),size=mesh(d)))
        rows.extend(r)
        save(f'quotient_dev_{worker}',rows)
        print(m,i,round(time.perf_counter()-tic,2),*['%.4g'%r[u]['gain']for u in (1,2,3,4,9,12)],flush=True)
if __name__=='__main__':
    if sys.argv[1:]and sys.argv[1]=='eval':dev(*map(int,sys.argv[2:]))
    else:make(*map(int,sys.argv[1:]))
