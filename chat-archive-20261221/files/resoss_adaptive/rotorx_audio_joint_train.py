"""Fit or transfer the identical acoustic gating network on angular estimates."""
from rotorx_audio_joint_pre import *
from rotorx_audio_model import static_fit,static_predict,fit_one,direct,parameters,PILOT,SEEDS
from rotorx_core import *
FIT_ARMS=(*ARMS,'joint_only')
def compose(core,z):
    return dict(context=core['context'],prior=core['prior'],dynamic=z['value'])
def exposed(name,k):
    if name not in TRAIN:raise ValueError(name)
    key=k.removesuffix('_only')
    obs=sample(name[:-1],int(name[-1]),True)
    core=inputs(name);z=fetch(name,key)
    assert len(z['value'])==len(core['context'])==len(obs['ids'])
    assert np.array_equal((abs(obs['hist'])>0).all((1,2)),z['active'])
    w=weights(obs['ids'],obs['note'])
    return compose(core,z),obs['target'],w,z,abs(obs['ref'])>0.
def prior_fit(info,w,present,pseudo=1.,steps=1000):
    sub=info['active'][:,None]&present
    lp=info['logp'][sub].astype(float)
    if len(lp)==0:raise ValueError('empty')
    weight=np.broadcast_to(w[:,None]/present.shape[1],present.shape)[sub]
    weight=weight/weight.sum()*314.
    density=np.exp(lp-lp.max(axis=1,keepdims=True))
    prob=np.ones(lp.shape[1])/lp.shape[1]
    obj=-np.inf
    for j in range(steps):
        z=density@prob
        val=np.dot(weight,np.log(z))+pseudo*np.log(prob).mean()
        if val<obj-1.e-9:raise ArithmeticError('decrease')
        obj=val
        votes=(weight/z)@density
        other=votes*prob+pseudo/len(prob)
        other/=other.sum()
        change=abs(other-prob).max()
        prob=other
        if change<=1.e-9:break
    return dict(prior=prob,iterations=j+1,change=change,objective=obj)
def aggregate(info,prob=None,temperature=1.):
    values=info['value']
    logits=temperature*info['logp'].astype(float)
    if prob is not None:logits+=np.log(prob)
    return np.sum(values*softmax(logits,axis=2),axis=2)
def trained_prior(info,model):
    return dict(mix=aggregate(info),eb=aggregate(info,model['prior']),
                scaled=aggregate(info,model['prior'],float(model['temperature'])))
def proposal(k):return 'only'if k.endswith('_only')else'dynamic'
def param(k,seed):return parameters('p_'+k,seed)
def linear_models(k,A,B):
    a,b,w,u,no=A;c,d,v,f,yes=B
    baseline=static_fit(a,b,w,c,d,v,'dynamic')
    model=prior_fit(u,w,no)
    def risk0(y):return np.dot(v,np.mean(abs(y-d)**2,axis=1))
    hits=[]
    for temp in (0.,.1,.25,.5,.75,1.,1.5):
        hits.append((risk0(aggregate(f,model['prior'],temp)),temp))
    model['temperature']=min(hits)[1]
    losses={name+'_risk':risk0(p)for name,p in trained_prior(f,model).items()}
    return dict(**baseline,method=k,**model,**losses)
def fit_arm(k,seeds):
    if k not in FIT_ARMS:raise KeyError(k)
    A=exposed('fit2',k);B=exposed('dev2',k)
    if not k.endswith('_only'):
        dest=param(k,0)
        if not dest.exists():archive(dest,linear_models(k,A,B),True)
        model=load(dest)
        row=dict(key=k,single=int(model['single']),penalty=float(model['lam']),
            iterations=int(model['iterations']),change=float(model['change']),temperature=float(model['temperature']),
            **{name:float(model[name+'_risk'])for name in ('solo','convex','ridge','mix','eb','scaled')})
        print(row,flush=True)
        write(f'audio_p_static_{k}',[row])
    rows=[]
    for seed in seeds:
        dest=param(k,seed)
        if not dest.exists():
            t=time.perf_counter()
            result=fit_one(*A[:3],*B[:3],proposal(k),seed)
            result.update(method=k,seconds=time.perf_counter()-t)
            archive(dest,result,True)
        model=load(dest)
        line=dict(seed=seed,key=k,risk=float(model['valid']),epoch=int(model['epoch']),
                reload=float(model['err']),seconds=float(model['seconds']))
        print(line,flush=True);rows.append(line)
    head='pilot'if seeds[0]==PILOT else'train'
    write(f'audio_p_{head}_{k}',rows)
if __name__=='__main__':
    if sys.argv[1]not in ('pilot','final'):raise KeyError
    repeat=[PILOT]if sys.argv[1]=='pilot'else SEEDS
    for k in sys.argv[2:]or FIT_ARMS:fit_arm(k,repeat)
