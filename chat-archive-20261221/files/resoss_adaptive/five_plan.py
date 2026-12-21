"""Independent training and scores. See five_protocol.md before interpreting them."""
from common import *
import five_oracle as fo, five_risk as fr, five_net as fn, five_free as ff, five_rings as fg
import node_physics as npy
import node_features as nf
from graph_plan import save_to,get
REPS=12
DRAWS=512
NODES=5
PRIORS=['base','rings']
EPS=[.06/65536,.06/256,.06/16]
SETTINGS=[(0,1,.010),(0,32,.010/np.sqrt(32)),(1,16,.0025),(2,16,.06/16)]
METHODS=['raw','smooth','rbf','grid','pair']
REFERENCE=['proxy','mills','posterior','linear5','linear7','linear9','instant']
COMPARISONS=[('rbf',k)for k in ['linear5','linear7','proxy','posterior','grid','pair','smooth','instant']]
COMPARISONS+=[('smooth',k)for k in ['linear7','raw','posterior']]
WEIGHT=ROOT/'five_models'
SCORE=ROOT/'five_scores'
def trainfile(i,j,u,k):return WEIGHT/f'{PRIORS[i]}_{j}_{u:02d}_{k}.npz'
def scorefile(i,j,u):return SCORE/f'{PRIORS[i]}_{j}_{u:02d}.npz'
def seed(i,j,u):return 1300000000+1000000*i+100000*j+5000*u
def test_seed(i,j,u):return 1310000000+3000000*i+600000*j+40000*u
def coef(r,d,k,model):
    if k in ('raw','smooth'):return fr.nets(r,d,model)
    if k=='rbf':return ff.coefficients(r,d,model)
    if k in ('grid','pair'):return fg.coefficients(r,d,model)
    if k in ('proxy','mills'):return fr.analytic(r,d,k)
    raise KeyError(k)
def predict(y,k,prior,eps,model=None,obs=None):
    if k=='instant':
        t=nf.estimate(y,eps)
        return fn.column(t['z']),fn.column(t['u'])/eps
    if k=='posterior' or k.startswith('linear'):
        rank=fo.N if k=='posterior' else int(k[6:])
        if prior=='rings':return fg.factors(y,rank)
        if rank==fo.N:return fo.factors(y,order=36)
        return fo.linear_factors(y,rank,order=36)
    if obs is None:obs=fr.extract(y)
    return fr.signed_factor(obs,coef(*obs[:2],k,model))
def allfiles():
    for j in range(len(EPS)):
        for u in range(REPS):
            for i in range(len(PRIORS)):
                yield i,j,u
def train():
    import torch
    torch.set_num_threads(1)
    for i,j,u in allfiles():
        files={k:trainfile(i,j,u,k)for k in METHODS}
        if all(f.exists()for f in files.values()):continue
        s=seed(i,j,u);a=EPS[j];prior=PRIORS[i]
        t=time.perf_counter()
        v=ff.uncoupled(4096,s,a,prior)
        y=v['y']
        x=fn.extract(y,a,mode='compact')
        gen=time.perf_counter()-t
        for k,f in files.items():
            if f.exists():continue
            t1=time.perf_counter()
            if k in ('raw','smooth'):
                model=fn.fit(x,fn.targets(v,a,k=='smooth'),s+3000,task='factor')
            elif k=='rbf':model=ff.fit(y,15,.005)
            else:model=fg.fit(y,k,40)
            model.update(seed=s,train_seconds=time.perf_counter()-t1,generate_seconds=gen,eps=a)
            z=predict(y[:64],k,prior,a,model)
            save_to(f,model)
            w=predict(-y[:64],k,prior,a,get(f))
            assert max(abs(p+q).max()for p,q in zip(z,w))<1.e-7
        print('train',prior,j,u,round(time.perf_counter()-t,2),flush=True)
    rows=[]
    for i,j,u in allfiles():
        for k in METHODS:
            m=get(trainfile(i,j,u,k))
            rows.append(dict(prior=PRIORS[i],j=j,eps=EPS[j],rep=u,method=k,
                 seed=int(m['seed']),seconds=float(m['train_seconds']),generate=float(m['generate_seconds'])))
    save('five_training',rows)
if __name__=='__main__':train()
