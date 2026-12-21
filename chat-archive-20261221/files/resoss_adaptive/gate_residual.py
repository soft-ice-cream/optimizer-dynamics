"""Learn a residual in expert log odds around a fixed moment-based mixture."""
from gate_pool import *
from gateaudit_mix import gate as physics_prior,mixture as physics_log
from scipy.special import ndtr
from dataclasses import dataclass

def moments(X):
    # Known condition only. X[:,31] is -log det L - 2 log(2 pi).
    h=np.expm1(X[:,28])
    b=np.expm1(X[:,30])
    s=np.sqrt(np.expm1(X[:,32])/4.)
    amp=np.expm1(X[:,25])
    shape=X[:,31]+2.*np.log(2.*np.pi)+4.*np.log(s)
    proximity=ndtr((amp-4.)/(sqrt(2.)*s))
    z=np.column_stack((np.log1p(30.*h),np.log1p(30.*b),np.log((.005+b)/(.005+h)),
          np.log(s),np.log1p(np.maximum(shape,0.)),np.log1p(amp),proximity))
    assert np.isfinite(z).all()
    return z
def features(X,name):
    z=moments(X)
    if name=='constant':return z[:,:1]*0.
    if name=='shape':return z
    if name=='invariant':return np.column_stack([z,X[:,1:12],X[:,18:25]])
    if name=='raw':return X[:,12:23]
    if name=='one':return z[:,:1]
    raise KeyError(name)
def base(X,source):
    if source=='constant':return np.broadcast_to(np.log(PRIOR),(len(X),8))
    if source=='physical':p=physics_prior(X)
    elif source=='balanced':p=physics_prior(X,1.)
    else:raise KeyError(source)
    # Keep the exact support selected by the pilot, including h=0.
    return np.where(p>0.,np.log(np.maximum(1.e-300,p)),-1000.)
def source_features(d,physical):
    return d['Xphysical'if physical else 'X']
@dataclass(frozen=True)
class Model:
    name:str
    method:str='slow'
    basis:str='shape'
    architecture:str='hidden'
    origin:str='physical'
    physical:bool=False
    reg:float=.01
    coeff:float=1.
def normalize_features(X,m):
    return np.clip((features(X,str(m['basis']))-m['mean'])/m['std'],-4.,4.)
def learned(X,m):
    A=normalize_features(X,m)
    for j in range(int(m['depth'])):
        A=A@m[f'W{j}']+m[f'B{j}']
        if j+1<int(m['depth']):A*=expit(A)
    return A
def weights_log(b,m):
    X=source_features(b,bool(m['physical']))
    return log_softmax(base(X,str(m['origin']))+learned(X,m),axis=1)
def observed(b,m):
    return logsumexp(b['local']+weights_log(b,m),axis=1)
def blend_matrix(a,n,cfg,cols):
    w=np.zeros((n,cols));w[:,0]=1.
    if cfg.method=='plain':return w
    if cfg.method=='anti':
        w[:,0]=w[:,4]=.5
        return w
    X=source_features(a,cfg.physical)[:n]
    h=np.expm1(X[:,28])
    p=cfg.coeff*np.ones(n)
    if cfg.method.startswith('fade_'):
        p=cfg.coeff/(1.+h)
    i={'slow':1,'full':2,'linear':3}[cfg.method.removeprefix('fade_')]
    w[:,i]=-p
    w[:,5:]=p[:,None]/(cols-5.)
    return w
def prepare_x(a,n,config):
    X=source_features(a,config.physical)[:n]
    z=features(X,config.basis)
    meta=dict(mean=z.mean(0),std=np.maximum(z.std(0),1.e-4),**config.__dict__)
    return normalize_features(X,meta),base(X,config.origin),meta

def train(a,n,configs,s,points=(60,150,300),width=16,batch=256,device='cuda',lr=.014):
    import torch
    assert len({c.architecture for c in configs})==1
    hidden=configs[0].architecture=='hidden'
    Z,L,meta=zip(*[prepare_x(a,n,u)for u in configs])
    cast=lambda x:torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32,device=device)
    W=max(q.shape[1]for q in Z)
    x=cast(np.stack([np.pad(q,((0,0),(0,W-q.shape[1])))for q in Z]))
    offset=cast(np.stack(L))
    raw=a['local'][:n]
    f=cast(raw-raw.max(-1,keepdims=True))
    coeff=np.stack([blend_matrix(a,n,p,f.shape[1])for p in configs])
    assert np.max(abs(coeff.sum(2)-1.))<1.e-10
    w=cast(coeff)
    regs=cast(np.array([p.reg for p in configs]))
    m=len(configs)
    sizes=[W,width,8]if hidden else [W,8]
    A=[];B=[]
    # Identical initialization by active input dimension, independent of the
    # other models in the batch. This makes separately fitted ablations match.
    dims=sorted({q.shape[1] for q in Z}|{1,7,25}) if hidden else [1]
    rng=np.random.default_rng(s)
    init={q:rng.uniform(-sqrt(3./q),sqrt(3./q),(q,width))
          for q in dims}
    for j,(l,r)in enumerate(zip(sizes,sizes[1:])):
        b=np.zeros((m,l,r))
        if hidden and j==0:
            for k,z in enumerate(Z):b[k,:z.shape[1]]=init[z.shape[1]]
        A.append(torch.nn.Parameter(cast(b)))
        B.append(torch.nn.Parameter(cast(np.zeros((m,1,r)))))
    opt=torch.optim.AdamW(A+B,lr=lr,weight_decay=.03,foreach=True)
    def forward(z):
        for j in range(len(A)):
            z=torch.bmm(z,A[j])+B[j]
            if j+1<len(A):z=torch.nn.functional.silu(z)
        return z
    ids=np.random.default_rng(s+1).integers(n,size=(max(points),batch))
    for k,i in enumerate(torch.as_tensor(ids,device=device)):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=lr*(.1+.9*.5*(1.+cos(k*pi/300.)))
        u=forward(x[:,i])
        d=u+offset[:,i]
        h=torch.logsumexp(d.unsqueeze(2)+f[i],dim=-1)
        ell=(w[:,i]*h).sum(-1)-torch.logsumexp(d,dim=-1)
        loss=-ell.mean(1)+.5*regs*(u*u).mean((1,2))
        loss.sum().backward()
        opt.step()
        if k+1 in points:
            with torch.no_grad():
                check=forward(x[:,:128]).cpu().numpy()
            models=[]
            for j,(z,v,c)in enumerate(zip(Z,meta,configs)):
                model=dict(v,n=n,seed=s,steps=k+1,depth=len(A),lr=lr,
                           distinct=len(np.unique(ids[:k+1])))
                for h,(r,b)in enumerate(zip(A,B)):
                    a0=r[j].detach().cpu().numpy().copy()
                    if h==0:a0=a0[:z.shape[1]].copy()
                    model[f'W{h}']=a0
                    model[f'B{h}']=b[j,0].detach().cpu().numpy().copy()
                err=abs(learned(source_features(a,c.physical)[:128],model)-check[j]).max()
                if not np.isfinite(err)or err>.001:raise ArithmeticError((c,err))
                model['export']=err
                models.append(model)
            yield k+1,models

def methods():
    return [Model('shape'),Model('shape_plain','plain'),Model('shape_fade','fade_slow'),
       Model('shape_anti','anti'),Model('shape_full','full'),Model('shape_linear_cv','linear'),
       Model('one','slow','one'),Model('invariant','slow','invariant'),
       Model('invariant_plain','plain','invariant'),Model('from_const','slow','shape',origin='constant'),
       Model('fixed','slow','constant','linear'),Model('fixed_plain','plain','constant','linear'),
       Model('affine','slow','shape','linear'),Model('affine_plain','plain','shape','linear'),
       Model('axis','slow','one','linear'),Model('affine_anti','anti','shape','linear')]
def dev_samples(r):
    v=[];b=[]
    for k in GROUPS:
        m=load(devpath(k,r));a=m['a']
        v.append({name:a[name] for name in ('local','X')})
        b.append({name:m['b'][name] for name in ('X','local','Y')})
    a={name:np.stack([u[name]for u in v],axis=1).reshape((-1,)+v[0][name].shape[1:])for name in v[0]}
    return a,join(b)

def experiment():
    device_settings()
    rows=[];anchor=[];start=time.perf_counter()
    for r in range(2):
        a,b=dev_samples(r)
        Y=b['Y'];v=b['local']
        ref=guarded(physics_log(v,physics_prior(b['X']))[:,None],Y)[:,0]
        for n in SIZES:
            for j in range(3):
                m=dict(a)
                m={key:value[j*n:j*n+n]for key,value in m.items()}
                s=4030000000+r*100000+j*5000
                for depth in ('linear','hidden'):
                    c=[replace(p,reg=g)for p in methods()if p.architecture==depth for g in (.0001,.001,.01,.1)]
                    for step,w in train(m,n,c,s):
                        scores=np.column_stack([observed(b,u)for u in w])
                        D=guarded(scores,Y)-ref[:,None]
                        for i,p in enumerate(c):
                            rows.append(dict(r=r,j=j,n=n,name=p.name,depth=p.architecture,steps=step,reg=p.reg,
                             gain=D[:,i].mean(),diff_first=(ref-guarded(v[:,:1],Y)[:,0]).mean(),
                             export=w[i]['export']))
                print('dev residual',r,n,j,round(time.perf_counter()-start,1),flush=True)
    save('gateres_dev',rows)
def select():
    u=table('gateres_dev')
    v=[]
    for n in SIZES:
        for m in methods():
            idx={}
            for r in u:
                if int(r['n'])!=n or r['name']!=m.name:continue
                idx.setdefault((float(r['reg']),int(r['steps'])),[]).append(float(r['gain']))
            assert len(idx)==12 and all(len(q)==6 for q in idx.values())
            p=max(idx,key=lambda x:np.mean(idx[x]))
            v.append(dict(n=n,name=m.name,reg=p[0],steps=p[1],gain=np.mean(idx[p]),mindev=min(idx[p]),maxdev=max(idx[p])))
            print(n,m.name,p,*[round(1.e3*q,4)for q in (np.mean(idx[p]),min(idx[p]),max(idx[p]))])
    save('gateres_selection',v)
if __name__=='__main__':
    if len(sys.argv)==1:experiment()
    select()
