"""Additional attribution tests and untouched changed-noise panel."""
from gate import read,fit,calibrate,SEEDS,torch,nn,np,OUT,WORK,json
def expand(d):
    Y=d['Y']
    d['wide']=d['X']
    d['evidence']=Y.copy()
    d['evidence'][:,62:]=0
    d['variance']=Y.copy()
    d['variance'][:,26:62]=0
    d['global']=Y.copy()
    d['global'][:,38:]=0
    return d

def infer(ck,d,key):
    z=ck['model']
    w=z['0.weight'].shape[0]
    model=nn.Sequential(nn.Linear(d[key].shape[1],w),nn.SiLU(),nn.Linear(w,13))
    model.load_state_dict(z)
    with torch.no_grad():
        g=model((torch.tensor(d[key],dtype=torch.float)-ck['mu'])/ck['sd']).softmax(1)[:,:12]
        return (g*torch.tensor(d['P'],dtype=torch.complex64)).sum(1).numpy()

def run(b):
    train,val,fresh,stress=[expand(read(b,s)) for s in ('train','val','fresh','stress')]
    scale=json.loads((OUT/f'calibration_{b}.json').read_text())['likelihood']
    res=[dict(base=d['B'],likelihood=d['M'],safe_likelihood=d['B']+scale*(d['M']-d['B'])) for d in (fresh,stress)]
    for name,key,width in [('small','X',24),('augmented','Y',24),('wide','wide',53),
                           ('evidence','evidence',24),('variance','variance',24),('global','global',24)]:
        for seed in SEEDS:
            fn=OUT/f'gate_{b}_{key}_{seed}.pt'
            if key in ('X','Y'):
                ck=torch.load(fn,weights_only=True)
            else:
                (pv,_),ck=fit(train,val,fresh,key,seed,width)
                ck['scale']=calibrate(val,pv)
                torch.save(ck,fn)
            for i,d in enumerate((fresh,stress)):
                pred=infer(ck,d,key)
                res[i].setdefault(name,[]).append(pred)
                res[i].setdefault('safe_'+name,[]).append(d['B']+ck['scale']*(pred-d['B']))
        for r in res:
            for m in (name,'safe_'+name): r[m]=np.stack(r[m],axis=1)
        print(b,name,[(abs(r['safe_'+name].T-d['y'])**2).mean().item() for r,d in zip(res,(fresh,stress))],flush=True)
    with np.load(WORK/f'gate_{b}.npz') as prev:
        for k in prev.files: np.testing.assert_allclose(prev[k],res[0][k],atol=1.e-6)
    for r,split in zip(res,('fresh','stress')):
        np.savez(WORK/f'probe_{b}_{split}.npz',**r)
if __name__=='__main__':
    for b in (2,1): run(b)
