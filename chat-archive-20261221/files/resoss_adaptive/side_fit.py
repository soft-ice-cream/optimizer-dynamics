"""Freeze all learned controls for the observation-window experiment."""
from side_learning import *
import soft_oracle as so
import micro_corrector as mc
import strong_linear as sl
import scalar_fit as sf
CFG=sf.CFG
REPS=12
MODES=('free','linear','simple','precision','oracle','measure','micro')
MODELS=ROOT/'side_models'
def dest(name,j):return MODELS/f'{name}_{j:02d}.npz'
def restore(name,j):
    with np.load(dest(name,j),allow_pickle=False) as f:
        bank={k:{a.split('__',1)[1]:f[a] for a in f.files if a.startswith(k+'__')}for k in MODES}
        return bank,f['timing']
def fit_one(i,j):
    name,eps,lam,n=CFG[i]
    s=950000000+1000000*i+30000*j
    seed=s+10000
    file=dest(name,j)
    y,m,p=so.generate(s,eps,lam,law='triple')
    if j==0:sl.save_models(MODELS/f'{name}_linear.npz',{'tangent':sl.fit(y,eps,lam)})
    q=batched(y.reshape(-1,12,16),eps)
    x=mc.generate(s,eps,lam,law='triple',order=2,thermal=True)
    q2=batched(x.reshape(-1,12,16),eps)
    assert q.shape==q2.shape
    bank={};timing=[];checks={}
    for mode in MODES:
        X=q2 if mode=='micro' else q
        soft={'measure':m,'oracle':p}.get(mode)
        method='free' if mode in ('measure','oracle','micro') else mode
        start=time.perf_counter()
        model=fit(X,eps,lam,'triple',seed,soft,method)
        timing.append(time.perf_counter()-start)
        out=export(model)
        bank.update({mode+'__'+k:v for k,v in out.items()})
        checks[mode]=predict(q[:512],model)
    np.savez_compressed(file,timing=timing,**bank)
    b,_=restore(name,j)
    err=max(abs(np_predict(q[:512],z)-checks[k]).max() for k,z in b.items())
    assert err<1.e-10
    return err
def run():
    torch.set_num_threads(1)
    MODELS.mkdir(exist_ok=True)
    rows=[]
    for j in range(REPS):
        for i,(name,eps,lam,n) in enumerate(CFG):
            ts=time.perf_counter()
            if not dest(name,j).exists():
                err=fit_one(i,j)
                print(name,j,round(time.perf_counter()-ts,2),err,flush=True)
            bank,t=restore(name,j)
            for mode,tm in zip(MODES,t):
                count=sum(np.size(a) for k,a in bank[mode].items()if k.startswith('net.'))
                # In simple, the input is zero, so only the last six biases can affect a prediction.
                rows.append(dict(case=name,rep=j,mode=mode,weights=count,steps=140,seconds=tm))
    save('side_training',rows)
if __name__=='__main__':run()
