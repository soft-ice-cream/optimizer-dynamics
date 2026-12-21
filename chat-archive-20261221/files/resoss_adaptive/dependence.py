"""Supervised simulation comparators with paired histories. No hidden measurements at inference."""
from common import *
import exchange as ex
import action_score as sc
from scipy.special import logsumexp
def contrastive(u,v):
    """Bidirectional, in-batch retrieval with dot-product logits."""
    b=len(u)
    a=u@v.T
    x=a-logsumexp(a,axis=0,keepdims=True)
    y=a-logsumexp(a,axis=1,keepdims=True)
    e=(.5*(np.exp(x)+np.exp(y))-np.eye(b))/b
    return -np.diag(.5*(x+y)).mean(),(e@v,e.T@u)
def back(a,w,t,l,e):
    v=(e@w[4].T)*(1-l*l)
    u=(v@w[2].T)*(1-t*t)
    return [a.T@u,u.sum(0),t.T@v,v.sum(0),l.T@e,e.sum(0)]
def fit(X,seed,h=24,rank=4,batch=128,steps=1200,lr=.0025):
    g=np.random.default_rng(seed)
    u=[ex.design(x,True) for x in X.transpose(2,0,1)]
    norm=[(a.mean(0),a.std(0)+1.e-9) for a in u]
    u=[(x-m)/s for x,(m,s) in zip(u,norm)]
    w=[sc.init(a.shape[1],h,rank,g) for a in u]
    par=w[0]+w[1]
    v=[np.zeros_like(x) for x in par]
    r=[x.copy() for x in v]
    for k in range(steps):
        ix=g.integers(0,len(X),size=batch)
        X1,X2=[a[ix] for a in u]
        a,c,d=sc.forward(X1,w[0])
        b,j,l=sc.forward(X2,w[1])
        loss,(da,db)=contrastive(a,b)
        gs=back(X1,w[0],c,d,da)+back(X2,w[1],j,l,db)
        step=lr*(.02+.49*(1+np.cos(np.pi*k/steps)))
        for i,t in enumerate(gs):
            v[i]=.9*v[i]+.1*t
            r[i]=.999*r[i]+.001*t*t
            par[i]*=1-step*.01
            par[i]-=step*v[i]/(1-.9**(k+1))/(np.sqrt(r[i]/(1-.999**(k+1)))+1.e-8)
    assert all(np.isfinite(z).all() for z in par)
    return w,norm
def predict(X,model):
    w,norm=model
    out=[]
    for x,p,(m,s) in zip(X.transpose(2,0,1),w,norm):
        out.append(sc.forward((ex.design(x,True)-m)/s,p)[0])
    return np.stack(out,2)
def train_suite(X,y,seed,replicates=3):
    ret={}
    for k in ('flow','cross','cca','infonce'):
        models=[]
        for r in range(replicates):
            if k=='infonce':
                model=fit(X,seed+100*r)
                scale=None
            else:
                model=ex.train(X,y,k,seed+100*r,odd=False)
                p=ex.predict(model,X)
                scale=p.std(0)
                v=ex.basic(X)['slope'][:,0]
                if k=='cca' and inner(p[:,0],v-v.mean())<0:scale*=-1.
            models.append((model,scale))
        ret[k]=models
    ret['linear']=ex.linear_cca(X,False)
    return ret
def transform(X,suite):
    ret={}
    for k,models in suite.items():
        if k=='linear':
            ret[k]=np.einsum('ijk,jk->ik',X,models)
        elif k=='infonce':
            ret[k]=np.concatenate([predict(X,z) for z,_ in models],axis=1)
        else:
            ret[k]=np.mean([ex.predict(z,X)/s for z,s in models],axis=0)
    return ret
def check():
    rng=np.random.default_rng(68300000)
    x,y=rng.normal(size=(2,37,19))
    w=[sc.init(19,24,5,rng) for _ in range(2)]
    a,b,c=sc.forward(x,w[0]);d,e,f=sc.forward(y,w[1])
    _,(u,v)=contrastive(a,d)
    gs=back(x,w[0],b,c,u)+back(y,w[1],e,f,v)
    errors=[]
    for _ in range(8):
        dirs=[rng.normal(size=p.shape)*.3 for p in w[0]+w[1]]
        def fn(t):
            q=[a+t*b for a,b in zip(w[0]+w[1],dirs)]
            return contrastive(sc.forward(x,q[:6])[0],sc.forward(y,q[6:])[0])[0]
        errors.append(abs((fn(1.e-6)-fn(-1.e-6))/(2.e-6)-sum((p*d).sum() for p,d in zip(gs,dirs))))
    assert max(errors)<1.e-7
    print(max(errors));record('infonce_check',dict(max_error=max(errors)))
if __name__=='__main__':check()
