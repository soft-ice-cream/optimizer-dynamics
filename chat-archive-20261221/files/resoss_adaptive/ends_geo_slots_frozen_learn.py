"""Matched-mixture learning with a common matrix readout and exact test loss.

All training targets are from one simulated static state per observation.
Exact posterior probabilities are reserved for independent evaluation.
"""
from common import np,sys,time,save,table,ci
from math import sqrt
from scipy.special import softmax
from paired_stats import adjust
from scipy.stats import ttest_1samp
from mixture_limit import D0,V0
from ends_geo_dev import DESIGN
from ends_audit_direct import sensor_rule
import ends_geo_slots_frozen as frozen
import ends_geo_slots_moment as matrix
import ends_geo_slots_matrix as nn
import ends_geo_slots_train as net

def _pack(v):
    return v[..., [0,2,1,1,3],[0,2,1,3,3]]

def _request(U,z):
    # U has packed layout [r0,r1,a0,cross,a1].
    return np.stack([U[:,:,0]*z[:,:,0],U[:,:,2]*z[:,:,1]+U[:,:,3]*z[:,:,3],
                     U[:,:,1]*z[:,:,2],U[:,:,3]*z[:,:,1]+U[:,:,4]*z[:,:,3]],axis=-1)

def _mom(S,D,a,b):
    u,v=map(_pack,matrix.raw_moments(S,D,a,b))
    return np.concatenate([u[...,:2],v[...,:2],u[...,2:],v[...,2:]],axis=-1)

def _context(m,z,w):
    n=len(z)
    u=z[:,:,[0,2]]+1j*z[:,:,[1,3]]
    r=np.ones((n,2))
    sigma=sensor_rule(u,r,w,m,0)[0][:,:,0]
    stats=net._features(u,np.zeros_like(u),r,np.zeros_like(w),w,sigma,m)
    # In the centered Gaussian experiment reversing any complete mode is a symmetry.
    stats[:,[10,30]]**=2
    # Evaluate the two clock hypotheses under a high-band sensor estimate.
    p0=1./(1.+np.exp(-stats[:,46]))
    p0=np.clip(p0,.005,.995)
    S=np.zeros((n,4,4));D=np.zeros_like(S)
    S[:,0,0]=S[:,1,1]=sigma[:,0]
    S[:,2,2]=S[:,3,3]=sigma[:,1]
    D[:,0,0]=D[:,2,2]=D0
    D[:,1,1]=D0+V0;D[:,3,3]=D0+V0*m*m
    a=w[0];b=w[2]
    P=_mom(S,D,a,b)
    D[:,1,3]=D[:,3,1]=m*V0
    P+=p0[:,None]*(_mom(S,D,a,b)-P)
    L=np.stack([np.linalg.cholesky(nn._mat(P[:,j:j+3]))for j in (4,7)],axis=1)
    # The five raw statistics per frequency are sufficient for the exact
    # finite posterior. A few grouped energies are shared by every readout.
    raw=np.concatenate([z*z,z[:,:,[1]]*z[:,:,[3]]],axis=-1)
    X=np.column_stack([stats,raw.reshape(n,-1)])
    return X,P,L

def records(setup,n,seed,test=False):
    m,K,c,w,d,S,D,p,C,W,L,logprior,R=setup
    g=np.random.default_rng(seed)
    labels=g.choice(len(p),size=n,p=p)
    z=(L[labels]@g.normal(size=(n,K-1,4,1)))[:,:,:,0]
    X,P,B=_context(m,z,w)
    U=_pack(W)
    T=_mom(S,D,w[0],w[2])
    target=T[labels]
    A=np.linalg.inv(B)
    angular=np.stack([nn._mat(target[:,j:j+3])for j in (4,7)],axis=1)
    M=A@angular@np.swapaxes(A,-1,-2)
    q=np.column_stack([target[:,:4]/P[:,:4],nn._triple(M[:,0]),nn._triple(M[:,1])])
    true=_request(U[labels],z)
    state=dict(X=X,P=P,B=B,z=z,T=q,labels=labels,actual=true,W=U,p=p,w=w,d=d,R=R,m=m)
    if test:
        logp=logprior-.5*np.einsum('nji,mjik,njk->nm',z,W,z,optimize=True)
        prob=softmax(logp,axis=1)
        G=(prob@U.reshape(len(p),-1)).reshape(n,K-1,5)
        state.update(exact=_request(G,z),known=prob@T)
    return state

def _angle_numpy(q,L):
    return nn._triple(L@nn._angles(q)@np.swapaxes(L,-1,-2))

def decode(state,q):
    if q.shape!=(len(state['z']),10):raise ValueError('Expected ten outputs per record.')
    B=state['B']
    return np.column_stack([state['P'][:,:4]*np.exp(q[:,:4]),
                            _angle_numpy(q[:,4:7],B[:,0]),_angle_numpy(q[:,7:10],B[:,1])])

def deploy(state,packed):
    """Precision action on every observed mode using only ten moments."""
    x=state['z'];w=state['w'];a=w[0];b=w[2]
    out=np.empty_like(x)
    P=packed[:,:2];Q=packed[:,2:4]
    rad=((P+a*Q)*(P+b*Q))[:,None]/(P[:,None]+w[None,:,None]*Q[:,None])
    out[:,:,[0,2]]=x[:,:,[0,2]]*rad
    U=packed[:,4:7];V=packed[:,7:10]
    A=U+a*V;B=U+b*V
    xx=x[:,:,1];yy=x[:,:,3]
    tx=A[:,0,None]*xx+A[:,1,None]*yy
    ty=A[:,1,None]*xx+A[:,2,None]*yy
    C=U[:,None]+w[None,:,None]*V[:,None]
    aa=C[:,:,0];ab=C[:,:,1];bb=C[:,:,2]
    det=aa*bb-ab*ab
    u=(tx*bb-ty*ab)/det;v=(ty*aa-tx*ab)/det
    out[:,:,1]=u*B[:,0,None]+v*B[:,1,None]
    out[:,:,3]=u*B[:,1,None]+v*B[:,2,None]
    return out

def _torch(z,base,L,w,q):
    import torch
    a=w[0];b=w[2]
    P=base[:,:2]*torch.exp(q[:,:2]);Q=base[:,2:4]*torch.exp(q[:,2:4])
    rad=((P+a*Q)*(P+b*Q))[:,None]/(P[:,None]+w[None,:,None]*Q[:,None])
    U=nn._angular(q[:,4:7],L[:,0]);V=nn._angular(q[:,7:10],L[:,1])
    A=U+a*V;B=U+b*V
    x=z[:,:,1];y=z[:,:,3]
    tx=A[:,0,None]*x+A[:,1,None]*y;ty=A[:,1,None]*x+A[:,2,None]*y
    C=U[:,None]+w[None,:,None]*V[:,None]
    aa=C[:,:,0];ab=C[:,:,1];bb=C[:,:,2]
    det=aa*bb-ab*ab;u=(tx*bb-ty*ab)/det;v=(ty*aa-tx*ab)/det
    return torch.stack([rad[:,:,0]*z[:,:,0],u*B[:,0,None]+v*B[:,1,None],
                        rad[:,:,1]*z[:,:,2],u*B[:,1,None]+v*B[:,2,None]],dim=2)

def train(x,seed,mode,*,steps=112,bs=128,lr=.0035,width=28,wd=.12,reg=.012):
    import torch
    from torch import nn as layers
    if 'exact'in x:raise ValueError('Training must not inspect exact test labels.')
    if mode not in ('matrix','classifier','direct','sym','combined'):raise KeyError(mode)
    X=x['X'];cfg,_=net.initialize(X,seed,'ridge')
    cfg.update(kind='mlp',mode=mode)
    torch.manual_seed(seed)
    nout=len(x['p'])if mode=='classifier'else 10
    body=layers.Sequential(layers.Linear(X.shape[1],width),layers.SiLU(),
        layers.Linear(width,width),layers.SiLU(),layers.Linear(width,nout))
    layers.init.zeros_(body[4].weight);layers.init.zeros_(body[4].bias)
    opt=torch.optim.AdamW(body.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.05*lr)
    E=torch.tensor(net._standard(X,cfg),dtype=torch.float32)
    oracle=torch.tensor(x['T'],dtype=torch.float32)
    cls=torch.tensor(x['labels'],dtype=torch.long)
    prior=torch.tensor(np.log(x['p']),dtype=torch.float32)
    if mode in ('direct','sym','combined'):
        z,P,B,w,d,R,y=[torch.tensor(x[k],dtype=torch.double)for k in
                       ('z','P','B','w','d','R','actual')]
        scale=((y@R)*d[None,:,None]).square().sum((1,2)).mean()
    idx=np.random.default_rng(seed+1).integers(len(X),size=(steps,bs))
    for j in torch.as_tensor(idx):
        opt.zero_grad(set_to_none=True)
        pred=body(E[j])
        q=4.*torch.tanh(pred/4.)
        loss=reg*(pred**2).mean()
        if mode=='classifier':
            loss=loss+layers.functional.cross_entropy(pred+prior,cls[j])
        if mode in ('matrix','combined'):
            t=oracle[j]
            value=(t[:,:4]*torch.expm1(-q[:,:4])+q[:,:4]).sum(1)
            for k in (4,7):value+=nn._angular_loss(q[:,k:k+3],t[:,k:k+3])
            loss=loss+(.1 if mode=='matrix'else .018)*value.mean()
        if mode in ('direct','sym','combined'):
            f=_torch(z[j],P[j],B[j],w,q.double())
            e=((f-y[j])@R)*d[None,:,None]
            if mode=='direct':e=e.sum(1)
            loss=loss+e.square().reshape(len(j),-1).sum(1).mean()/scale
        loss.backward()
        torch.nn.utils.clip_grad_norm_(body.parameters(),2.)
        opt.step();sch.step()
    n=min(128,len(X))
    with torch.no_grad():check=body(E[:n]).numpy()
    net.extract(cfg,body,X[:n],check)
    return cfg

def predict(x,cfg):
    pred=net.inference(x['X'],cfg)
    if cfg['mode']=='classifier':
        p=softmax(pred+np.log(x['p']),axis=1)
        a=(p@x['W'].reshape(len(x['p']),-1)).reshape(len(pred),-1,5)
        return _request(a,x['z'])
    return deploy(x,decode(x,4.*np.tanh(pred/4.)))

def metric(x,y,alt=False):
    R=x['R'].copy()
    if alt:
        R[[0,2],0]=[R[2,0],-R[0,0]]
        R[[1,3],1]=[R[3,1],-R[1,1]]
    z=x['d'][None,:,None]*(y@R)
    return .5*(z*z).sum((1,2)).mean()

MODES=('matrix','direct','sym','combined','classifier')
ALL=('plugin','projected',*MODES)
def trial(i,u,seed,n,test,*,steps=112,check=False):
    m,K,c=DESIGN[i]
    data=frozen.model(i)
    tr=records(data,n,seed)
    te=records(data,test,seed+1,test=True)
    vals=dict(i=i,m=m,K=K,c=c,u=u,n=n,ntest=test,seed=seed)
    info=vals['information']=metric(te,te['exact'])
    vals['alt_info']=metric(te,te['exact'],True)
    def store(key,y):
        diff=y-te['exact']
        vals['mse_'+key]=metric(te,diff)
        vals['alt_'+key]=metric(te,diff,True)
    store('plugin',deploy(te,te['P']))
    store('projected',deploy(te,te['known']))
    nrm=np.sum(te['p'])
    assert abs(nrm-1.)<1.e-10
    for key in MODES:
        t0=time.perf_counter()
        model=train(tr,seed+4,key,steps=steps)
        t1=time.perf_counter()
        y=predict(te,model)
        t2=time.perf_counter()
        vals['fit_'+key]=t1-t0
        vals['deploy_'+key]=(t2-t1)*1.e6/test
        vals['export_'+key]=float(model['export'])
        store(key,y)
    if check:vals['verification']=verify(te,seed+6)
    for gain,direct in PAIRS:
        vals[gain+'_vs_'+direct]=vals['mse_'+direct]-vals['mse_'+gain]
        vals['other_'+gain+'_vs_'+direct]=vals['alt_'+direct]-vals['alt_'+gain]
    assert np.isfinite(list(vals.values())).all()and info>0.
    return vals

def verify(x,seed):
    import torch
    q=np.random.default_rng(seed).normal(size=(len(x['z']),10))*.2
    v=deploy(x,decode(x,q))
    z0=_torch(*[torch.tensor(x[k],dtype=torch.double)for k in ('z','P','B','w')],
              torch.tensor(q,dtype=torch.double)).numpy()
    err=np.max(abs(v-z0)/(1.+abs(v)))
    assert err<1.e-8,err
    signs=np.random.default_rng(seed+1).choice([-1.,1.],size=x['z'].shape[:2]+(1,))
    X,P,B=_context(x['m'],x['z']*signs,x['w'])
    h=max(np.max(abs(X-x['X'])),np.max(abs(P-x['P'])),np.max(abs(B-x['B'])))
    assert h<1.e-10,h
    return float(max(err,h))

PAIRS=(('matrix','plugin'),('matrix','direct'),('sym','direct'),('combined','direct'),
       ('combined','sym'),('matrix','classifier'),('combined','classifier'),('combined','matrix'))

def dev(*indices):
    rows=[]
    for i in indices or (0,3,6,9,12,15):
        tic=time.perf_counter()
        row=trial(i,0,3009173000+100*i,2048,1024,check=True)
        rows.append(row)
        print('frozen',i,round(time.perf_counter()-tic,1),
              *['%.5g'%(row['mse_'+k]/row['information'])for k in ALL],flush=True)
    save('ends_geo_slots_frozen_learn_dev',rows)

if __name__=='__main__':
    from ends_geo_pf_neural import configure
    configure()
    dev(*map(int,sys.argv[1:]))
