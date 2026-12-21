"""Fit conditional projected Hessians, with hidden Gaussian increments integrated out."""
from node_graph import *
from node_fit import ResponseNet,nn,torch,tensor,export,metrics
import node_curvature as cur
@lru_cache(None)
def order():
    a=np.arange(2*D).reshape(2,T,2).transpose(1,0,2).reshape(T,4)
    return a
def moment_labels(d,x,estimate_mu,s,eps=.06,batch=512):
    """Use exactly the same seed and batch size as singletons. Center about fitted means."""
    if not ('su' in d and 'sm' in d):
        raise ValueError('Rao-Blackwellized latent labels required.')
    B=len(d['y'])
    r,l=decompose(d,True)
    err=np.concatenate([column(r-estimate_mu[0]),column(l-estimate_mu[1])],1)
    result=[]
    for k in range(0,B,batch):
        size=min(B-k,batch)
        seed=s+10*(k//batch)
        p=parameters(size,1,seed,eps)
        w=randoms(p,seed+1)
        check=integrate(p,w)[0][:,0]
        assert np.max(abs(check-d['y'][k:k+size]))<1.e-12
        C,A=cur.moments(w[1][:,:,0].T,*[p[key][:,0]for key in ('a','b','sigma')],p['h'])
        q=err[k:k+size]
        C+=q[:,:,None]*q[:,None]
        R=-tr(exchange(tr(exchange(C))))
        R[:,:D,:D]+=A
        result.append(R)
    return np.concatenate(result)
def local(H,v):
    # H in [all positions,all adjoints] order. Use congruence per node, period and factor.
    B=len(H)
    O=maps(v)
    r=H.reshape(B,2,D,2,D).transpose(0,1,3,2,4)
    X=tr(O[:,None,None])@r@O[:,None,None]
    return X.transpose(0,1,3,2,4).reshape(B,2*D,2*D)
def pack(K):
    n=len(K);p=order()
    i=np.arange(T)[:,None]
    j=(i+np.arange(T)[None,:])%T
    return K[:,p[:,:,None,None],p[j][:,None,:,:]].reshape(n,T,-1)
def unpack(a):
    p=order()
    i=np.arange(T)[:,None]
    j=(i+np.arange(T)[None,:])%T
    K=np.empty((len(a),2*D,2*D))
    K[:,p[:,:,None,None],p[j][:,None,:,:]]=a.reshape(len(a),T,4,T,4)
    return K
def expandH(H):
    if H.shape[-1]==2*D:return H
    K=np.zeros((len(H),2*D,2*D))
    K[:,:D,:D]=H
    return K
def prediction(f,params,constant=False):
    if constant:return np.broadcast_to(params['intercept'],(len(f['v']),T,len(params['intercept'])))
    x,_,_=encode(f,str(params['kind']),params['mu'],params['sd'])
    def lin(a,j):return a@params[f'w{j}'].T+params[f'b{j}']
    def activation(a):return a*expit(a)
    a=activation(lin(x,0))
    for j in range(1,int(params['depth'])+1):a=a+activation(lin(both(a),j))
    delta=lin(a,int(params['depth'])+1)
    return params['intercept']+params['scale']*delta
def Hessian(x,H,params,constant=False):
    alpha=x['coef']
    # Nominal amplitude of L varies with sqrt(eps), so rescale the off-diagonal and position blocks.
    w=np.concatenate([np.repeat(alpha[:,None],D,1),np.ones((len(alpha),D))],1)
    part=unpack(prediction(x,params,constant))
    q=local(.5*(part+tr(part)),x['v'].conj())
    return expandH(H)+q*w[:,:,None]*w[:,None,:]
def fit_H(x,H,target,seed,kind='slow',width=32,depth=2,steps=600,bs=64,lr=.002):
    torch.manual_seed(seed)
    g=np.random.default_rng(seed)
    val=pack(local(target-expandH(H),x['v']))
    m=val.mean((0,1))
    sd=np.maximum(val.std((0,1)),.002)
    a,mu,sigma=encode(x,kind)
    A=tensor(a);B=tensor((val-m)/sd)
    z=ResponseNet(a.shape[-1],width,depth,16*T)
    opt=torch.optim.AdamW(z.parameters(),lr=lr,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.03*lr)
    for i in torch.tensor(g.integers(len(A),size=(steps,bs))):
        opt.zero_grad(set_to_none=True)
        obj=((z(A[i])-B[i])**2).mean()
        obj.backward();nn.utils.clip_grad_norm_(z.parameters(),1.)
        opt.step();sch.step()
    p=export(z,kind,mu,sigma,1,sd)
    p['intercept']=m
    with torch.no_grad():ref=z(A[:32]).numpy()*sd+m
    ans=prediction({k:a[:32] for k,a in x.items()},p)
    p['storage_error']=abs(ans-ref).max()
    assert p['storage_error']<5.e-6
    return p
def train_split(d,x,mu,s,steps=600,kind='slow'):
    H=precision(d['y'],.06)
    target=moment_labels(d,x,mu,s)
    return fit_H(x,H,target,s+911,steps=steps,kind=kind)
def load(name):
    with np.load(name,allow_pickle=False) as z:return dict(z)
def hvariants(x,H,model):
    yield 'instant',H
    for mode in ('constant','net'):
        K=Hessian(x,H,model,constant=mode=='constant')
        yield mode+'_qq',K[:,:D,:D]
        yield mode,K
def verify():
    torch.set_num_threads(1)
    s=1148900000;m=128
    d=singletons(m,s,smoothed=True)
    x=blocks(d['y'])
    mu=infer(x,load(ROOT/'node_dev_full_1_mse_1.npz'))
    K=moment_labels(d,x,mu,s)
    r=local(K,x['v'])
    err=dict(pack=abs(K-unpack(pack(K))).max(),coord=abs(K-local(r,x['v'].conj())).max(),
             symmetry=abs(K-tr(K)).max())
    H=precision(d['y'],.06)
    a=fit_H(x,H,K,s+900,steps=4)
    k=Hessian(x,H,a)
    err['symmetry_predict']=abs(k-tr(k)).max()
    err['preserve']=abs(k-Hessian(x,H,dict(a,scale=np.zeros_like(a['scale']),
                 intercept=np.zeros_like(a['intercept'])))-(k-expandH(H))).max()
    print(err,flush=True);assert max(err.values())<1.e-10
    record('node_second_check',err)
def pilot():
    s=1149000000;m=6144
    now=time.perf_counter()
    d=singletons(m,s,smoothed=True)
    x=blocks(d['y'])
    model=load(ROOT/'node_dev_full_1_mse_1.npz')
    mu=infer(x,model)
    # First moments were fitted independently on a separate set of null nodes.
    hm=train_split(d,x,mu,s)
    np.savez_compressed(ROOT/'node_second_dev.npz',**hm)
    del d,x,mu
    print('training',round(time.perf_counter()-now,1),flush=True)
    rows=[]
    for c,(n,lam,eps) in enumerate([(5,.5,.06),(10,1.,.06),(5,1.,.06),(5,.5,.015),(10,.5,.06),(10,1.5,.06)]):
        pred={};labels=[]
        for j in range(8):
            y,g=simulate(128,n,1149100000+c*1000+20*j,eps,lam)
            labels.append(g)
            y=y.reshape(-1,T,P)
            x=blocks(y,eps)
            H=precision(y,eps)
            mu=infer(x,model)
            a,r=build(x,n,H)
            pred.setdefault('analytic_bp',[]).append(edge_posterior(a,r,lam))
            for key,k in hvariants(x,H,hm):
                a,r=build(x,n,k,mu)
                for method in ('prior','bp'):
                    pred.setdefault(key+'_'+method,[]).append(edge_posterior(a,r,lam,method))
        g=np.concatenate(labels)
        for key,values in pred.items():
            rows.append(dict(case=c,n=n,lam=lam,eps=eps,method=key,**metrics(g,np.concatenate(values),1.)))
        save('node_second_dev',rows)
        print(c,[(r['method'],round(float(r['auc']),4),round(float(r['bce']),4))for r in rows
              if r['case']==c and r['method'].endswith('bp')],flush=True)
if __name__=='__main__':verify();pilot()
