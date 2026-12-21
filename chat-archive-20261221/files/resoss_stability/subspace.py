"""Train-only selection of four directions. Additional sparse-pair diagnostic."""
from boundary import *
def spaces(key):
    with np.load(OUT/f'pref_{key}.npz') as data:
        task=int(data['task'])
        x,y,U,V=[data[k]for k in ('x','y','U','V')]
        _,M,_=build(task,x,y,U,V)
    H=M.T@M/len(x)
    l,w=np.linalg.eigh(H)
    keep=l>1.e-10*l[-1]
    l,w=l[keep],w[:,keep]
    q=(M@w).reshape(*y.shape,-1)
    obj=Model(l,q,dtype=torch.float32 if task==0 else torch.float64)
    a,v,_=obj.energy_basis(.9)
    m,res,it,x=obj.solve(.9)
    X=x.double().cpu().numpy()
    # Top left singular vectors of symmetric X, found via absolute eigenvalues.
    vals,vecs=np.linalg.eigh((X+X.T)/2)
    rng=np.random.default_rng(198200+int(data_id(key)))
    masks={'curv':w[:,-4:],'energy':w[:,np.argsort(v)[-4:]],
           'modal':w[:,np.argsort((X**2).sum(1))[-4:]],
           'joint':w@vecs[:,np.argsort(abs(vals))[-4:]],
           'random':w[:,rng.choice(len(l),size=4,replace=False)]}
    for q in masks.values():assert np.allclose(q.T@q,np.eye(4),atol=1.e-9)
    np.savez(OUT/f'proj_{key}.npz',a=a,m=m,res=res,it=it,**masks)
    return res,it
def data_id(key):
    task,r,phase=map(int,key.split('_'))
    return 1000*task+r*2+phase
def sparse():
    rows=[]
    for j in range(1,36,3):
        with (OUT/f'b_{j}.csv').open(encoding='utf8') as f:d=next(csv.DictReader(f))
        key='_'.join(d[k]for k in ('task','r','t'))
        l,Q,_=features(key)
        obj=Model(l,Q,dtype=torch.float32 if j<12 else torch.float64)
        a,v,_=obj.energy_basis(.9)
        x=torch.diag(torch.as_tensor(v,device=DEV,dtype=obj.dtype))
        z=obj.apply_noise_uncentred(x).double().cpu().numpy()
        u,h=np.triu_indices(len(l),1)
        m=max(1,round(.05*len(u)))
        weights=z[u,h]**2
        g=obj.G.cpu().numpy()[u,h]
        rec=dict(j=j,task=int(d['task']),n=len(u),keep=m,**{k:float(d[k])for k in ['energy','full','near','random']})
        for name,s in [('drive',weights),('both',weights/(a+.9/.19*g))]:
            ind=np.argpartition(-s,m-1)[:m]
            mask=np.eye(len(l),dtype=bool);mask[u[ind],h[ind]]=True
            mask|=mask.T.copy()
            val,err,it,_=obj.solve(.9,torch.as_tensor(mask,device=DEV))
            rec.update({name:.1/val,name+'_res':err,name+'_n':it})
        rows.append(rec)
        print('pairs',key,flush=True)
    save(OUT/'sparse.csv',rows)
def states():
    start=time.perf_counter()
    for r in range(100,112):
        for task in range(3):
            for phase in (0,1):
                key=f'{task}_{r}_{phase}'
                res,it=spaces(key)
                print(key,'res %.3g'%res,it,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    if 'sparse' in sys.argv:sparse()
    if 'states' in sys.argv:states()
