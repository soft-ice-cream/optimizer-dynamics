"""Learn conditional slope noise from independent unconnected records, without hidden-state labels."""
from slope import *
from node_graph import line_graph,patterns
from node_fit import metrics
from scipy.special import logit
from scipy.special import log_softmax
def tensor(a):return torch.tensor(a,dtype=torch.float32)
def normalize(x):
    a=x['feature']
    s=np.std(a,0)
    return a.mean(0),np.where(s<1.e-8,0.,s)
def inputs(a,m,s):
    return np.clip(np.divide(a-m,s,out=np.zeros_like(a),where=s>0.),-8.,8.)
def raw_net(x,params):
    z=inputs(x['feature'],params['m'],params['s'])
    for j in (0,2,4):
        z=z@params[f'{j}.weight'].T+params[f'{j}.bias']
        if j<4:z=z*expit(z)
    return z.reshape(len(z),-1,6)
def density(x,p):
    z=raw_net(x,p)
    base=x['mean'][:,None] if p['physical'] else 0.
    lw=log_softmax(z[...,0],axis=1)
    mean=base+.5*z[...,1:3]
    a,b,c=np.moveaxis(z[...,3:],2,0)
    a=np.exp(-2.*np.tanh(a*.5));b=np.exp(-2.*np.tanh(b*.5));c=np.tanh(c)
    W=np.stack([a*a+c*c,c*b,c*b,b*b],axis=-1).reshape(*a.shape,2,2)
    return lw,mean,W
def likelihood(mixture,t):
    lw,mu,W=mixture
    h=t[:,None,:]-mu
    return logsumexp(lw+.5*np.linalg.slogdet(W)[1]-.5*np.sum(mat(W,h)*h,-1),1)
def fit_density(x,seed,k=3,width=24,steps=480,batch=96,physical=True):
    g=np.random.default_rng(seed)
    torch.manual_seed(seed)
    m,s=normalize(x)
    z=tensor(inputs(x['feature'],m,s))
    t=tensor(x['t']-(x['mean'] if physical else 0.))
    net=nn.Sequential(nn.Linear(z.shape[1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,6*k))
    with torch.no_grad():
        net[-1].weight.mul_(.2)
        net[-1].bias.zero_()
        if k>1:net[-1].bias.reshape(k,-1)[:,3:5]=torch.linspace(-.3,.3,k)[:,None]
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    def logp(idx):
        a=net(z[idx]).reshape(-1,k,6)
        p=F.log_softmax(a[:,:,0],dim=1)
        l=(-2.*torch.tanh(.5*a[:,:,3:5]))
        r=t[idx,None,:]-.5*a[:,:,1:3]
        b=r*l.exp()
        val=b[:,:,0].square()+(b[:,:,1]+torch.tanh(a[:,:,5])*r[:,:,0]).square()
        return torch.logsumexp(p+l.sum(-1)-.5*val,dim=1)
    for idx in torch.tensor(g.integers(len(z),size=(steps,batch))):
        opt.zero_grad(set_to_none=True)
        loss=-logp(idx).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step();sch.step()
    model=dict(m=m,s=s,k=k,physical=physical,**{k:v.detach().numpy().copy() for k,v in net.state_dict().items()})
    with torch.no_grad():reference=logp(slice(0,64)).numpy()
    a={k:v[:64] for k,v in x.items()}
    value=likelihood(density(a,model),a['t'])
    model['error']=float(np.max(abs(reference-value)/(1.+abs(value))))
    assert model['error']<5.e-6
    return model
def assemble_tables(x,mixture,n,beta):
    """One factor per node over its incident edges. The graph prior is not yet included."""
    lw,mu,R=mixture
    i,j,edges,neighbors,_=line_graph(n)
    B=len(x['x'])//n
    p=patterns(n-1)
    g=x['x'].reshape(B,n,2)[:,neighbors]
    disp=(p@g).reshape(B*n,len(p),2)
    obs=x['t'][:,None,:]-beta*disp@tr(x['W'])
    a=lw+.5*np.linalg.slogdet(R)[1]
    out=None
    for k in range(lw.shape[1]):
        h=obs-mu[:,k,None,:]
        r=a[:,k,None]-.5*np.sum((h@R[:,k])*h,axis=2)
        out=r if out is None else np.logaddexp(out,r)
    return out.reshape(B,n,len(p))
@lru_cache(None)
def neighbors_map(n):
    i,j,edges,neighbors,_=line_graph(n)
    index=np.zeros((n,len(i)),int)
    for t in range(n):index[t,edges[t]]=np.arange(n-1)
    flat=neighbors*(n-1)+index[neighbors,edges]
    return flat,i*(n-1)+index[i,np.arange(len(i))],j*(n-1)+index[j,np.arange(len(i))]
def table_bp(U,prior=.5,steps=10,damp=.6):
    B,n,k=U.shape
    mate,left,right=neighbors_map(n)
    prior=logit(prior)
    msg=np.zeros((B,n,n-1))
    p=patterns(n-1)
    for j in range(steps):
        recv=prior+msg.reshape(B,-1)[:,mate]
        h=U+recv@p.T
        prob=np.exp(h-np.max(h,axis=-1,keepdims=True))
        r=prob@p
        z=prob@(1.-p)
        fresh=np.log(np.maximum(1.e-260,r))-np.log(np.maximum(1.e-260,z))-recv
        msg=fresh if not j else msg+damp*(fresh-msg)
    v=msg.reshape(B,-1)
    return prior+v[:,left]+v[:,right]
def table_exact(U,prior=.5):
    B,n,k=U.shape
    _,_,edges,_,_=line_graph(n)
    p=patterns(int(n*(n-1)/2))
    bits=(p[:,edges]@(2**np.arange(n-1))).astype(int)
    q=logit(prior)*p.sum(1)[None,:]+np.sum(U[:,np.arange(n),bits],axis=-1)
    return np.column_stack([logsumexp(q[:,j==1.],1)-logsumexp(q[:,j==0.],1) for j in p.T])
def score_density(x,mix,n,beta,exact=False,bs=128):
    out=[]
    for offset in range(0,len(x['x']),bs*n):
        idx=slice(offset,offset+bs*n)
        u=assemble_tables({k:v[idx] for k,v in x.items()},tuple(a[idx] for a in mix),n,beta)
        out.append(table_exact(u) if exact else table_bp(u))
    return np.concatenate(out)
def verify():
    import node_graph as ng
    torch.set_num_threads(1)
    n=5
    d=empty(320,1156100000,eps=.00375)
    x=estimate(d['y'],.00375)
    err={}
    for k in (1,3):
        p=fit_density(x,1156110000,k=k,steps=50)
        mix=density(x,p)
        u=assemble_tables(x,mix,n,.01)
        a=table_exact(u)
        if k==1:
            s,v=coefficients(x,mix,n)
            exact=ng.edge_posterior(s,v,.01,method='exact')
            err['graph_exact']=abs(a-exact).max()
        f=table_exact(u[:3,:2,:2])
        g=table_bp(u[:3,:2,:2])
        err['single'+str(k)]=abs(f-g).max()
        z=table_bp(u,steps=10)
        assert np.isfinite(z).all()
        y=score_density(x,mix,n,.01,bs=8)
        err['chunks'+str(k)]=abs(z-y).max()
    print(err,flush=True);assert max(err.values())<1.e-8
    record('null_density_check',err)
def baseline(y,n,eps,beta):
    import node_graph as ng
    b=ng.blocks(y,eps)
    h=ng.precision(y,eps)
    s,Q=ng.build(b,n,h)
    return ng.edge_posterior(s,Q,beta/eps)
def fitset(seed,eps,m=4096):
    y=singletons(m,seed,eps)['y']
    x=estimate(y,eps)
    return {k:fit_density(x,seed+1000,k=k) for k in (1,3)}
def pilot():
    torch.set_num_threads(1)
    cases=[(.06,.06),(.00375,.0075),(.000234375,.00375),(.0000146484375,.003),(.00000091552734375,.003)]
    rows=[]
    for j,(eps,beta) in enumerate(cases):
        s=1156200000+j*30000
        models=fitset(s,eps)
        for key,model in models.items():np.savez_compressed(ROOT/f'null_density_{j}_{key}.npz',**model)
        for n in [5,10]:
            m=1024
            y,a=simulate(m,n,s+1000*n,eps,beta/eps)
            y=y.reshape(-1,T,P)
            x=estimate(y,eps)
            pred={'instant':baseline(y,n,eps,beta)}
            for key,mix in [('center',law(x,'center')),('physical',law(x,'physical'))]+[
                             ('mix'+str(k),density(x,v))for k,v in models.items()]:
                S0,Q=coefficients(x,mix,n)
                pred[key+'_first']=beta*S0
                pred[key+'_bp']=edge_posterior(S0,Q,beta)
                if key=='mix3' or n==5:
                    pred[key+'_star']=score_density(x,mix,n,beta)
                    if n==5:pred[key+'_exact']=score_density(x,mix,n,beta,True)
            for key,val in pred.items():
                rows.append(dict(case=j,n=n,eps=eps,beta=beta,method=key,**metrics(a,val,1.)))
            save('null_density_dev',rows)
            print(j,n,[(k,round(float(metrics(a,v,1.)['auc']),3),
               round(float(metrics(a,v,1.)['bce']),3))for k,v in pred.items()
               if k in ('instant','center_bp','physical_bp','mix1_bp','mix3_bp','mix3_star')],flush=True)
if __name__=='__main__':verify();pilot()
