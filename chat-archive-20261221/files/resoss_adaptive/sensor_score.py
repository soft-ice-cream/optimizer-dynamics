"""Unrestricted regularized classifier for the labeled null versus the sign mixture.
Decision statistics for scalar displacements with calibrated nuisance distributions.
"""
from clock_likelihood import *
import sensor_avg as sa
from scipy.special import expit
def projected(comp,eps,lam):
    h,mixture=reduce_cells(comp,'split')
    u=np.column_stack([h.real,h.imag])
    nodes,w=np.polynomial.legendre.leggauss(4)
    k=eps*lam*(.62+.34*nodes)
    base=logsumexp(np.stack([v for v,G in mixture]),axis=0)
    terms=[];features=[];local=0.
    for log,G in mixture:
        a=(G[:,0,1:]*u).sum(1)
        b=np.einsum('ni,nij,nj->n',u,G[:,1:,1:],u)
        lp=log-base
        v=a[:,None]*k
        ln=np.logaddexp(v,-v)-np.log(2.)-.5*b[:,None]*k*k
        ev=logsumexp(ln+np.log(w/2),axis=1)
        terms.append(lp+ev)
        L=.5*(a*a-b)*np.dot(w/2,k*k)
        local+=np.exp(lp)*L
        features.extend([np.exp(lp),ev,np.exp(lp)*ev,a*eps*lam,b*(eps*lam)**2])
    logratio=logsumexp(np.stack(terms),axis=0)
    return logratio,local,np.column_stack(features)
def stats(x,eps,lam):
    comp=components(x,eps)
    ll,local,f=projected(comp,eps,lam)
    h=project_cells(reduce_cells(comp,'split'),eps,lam)
    P,F=representation(x,kind='slim')
    r=abs(x)**2
    slopes=np.einsum('ntj,t->nj',r,SLOPE)
    combo=-slopes.prod(1)
    # Sign-symmetric 1:2 interaction, instantaneous phase and co-moments as conventional references.
    g=hs.harmonic(x,2)@TRAP
    cross=-combo*(g*g).real
    A=np.column_stack([ll,np.tanh(ll*.5),h.real,h.imag,np.tanh(local*.5),combo,cross,abs(h)**2])
    B=np.column_stack([A,f,F,P.real,P.imag])
    return dict(llr=ll,local=local,angular=h.real,cross=cross,slope=combo,lock=(g*g).real),A,B
def feature_sets(path,eps,lam):
    # path has shape (independent sources, branches, periods, samples).
    x=path@sa.BASIS
    n,l=x.shape[:2]
    y=x.reshape(-1,12,2)
    z=stats(y,eps,lam)
    sets={'score':z[1],'wide':z[2],'dft':np.stack([y.real,y.imag],-1).reshape(len(y),-1),
        'raw':path.reshape(len(y),-1)}
    return z[0],{k:q.reshape(n,l,-1) for k,q in sets.items()}
def generate(seed,eps,lam,kind,total=6144):
    if kind=='independent':
        x=sa.data(total//2,seed,eps,lam,'on','raw')
        z=sa.data(total//2,seed+3000,eps,lam,'off','raw')
        return np.concatenate([x,z],1)
    return sa.data(total//(2 if kind=='pair' else 3),seed,eps,lam,kind,'raw')
def zeros(n):return np.zeros(n)
def target(law):
    if law=='triple':return np.array([.25,.25,.5]),np.array([1.,1.,-1.])
    return np.array([.5,.5]),np.array([1.,-1.])
def gradients(q,w,d,label,c,loss):
    x=q.reshape(-1,q.shape[-1])
    y,a,b=sc.forward(x,w)
    z=y.reshape(q.shape[:2])
    if loss=='square':
        resid=(z-label/c)*d/len(q)
        val=(.5*(z-label/c)**2*d).sum()/len(q)
    elif loss=='logistic':
        resid=-expit(-label*z)*label*d/len(q)
        val=(np.logaddexp(0.,-label*z)*d).sum()/len(q)
    else:raise ValueError(loss)
    v=resid.reshape(-1,1)
    r=(v@w[4].T)*(1.-b*b)
    t=(r@w[2].T)*(1.-a*a)
    return val,[x.T@t,t.sum(0),a.T@r,r.sum(0),b.T@v,v.sum(0)]
def train(Q,law,seed,c,steps=60,width=32,rows=480,lr=.003,loss='square'):
    n,L,p=Q.shape
    d,label=target(law)
    assert L==len(d) and rows%L==0
    A=Q.reshape(-1,p)
    m=A.mean(0)
    s=A.std(0)+1.e-7
    a=(Q-m)/s
    g=np.random.default_rng(seed)
    w=sc.init(p,width,1,g)
    v=[np.zeros_like(b) for b in w];r=[b.copy() for b in v]
    for j in range(steps):
        ix=g.integers(0,n,size=rows//L)
        _,gs=gradients(a[ix],w,d,label,c,loss)
        step=lr*(.03+.485*(1.+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q;r[i]=.999*r[i]+.001*q*q
            w[i]*=1.-.01*step
            w[i]-=step*v[i]/(1.-.9**(j+1))/(np.sqrt(r[i]/(1.-.999**(j+1)))+1.e-8)
    # Simultaneous ordinary ridge classifier, same unweighted standardization.
    X=a.reshape(-1,p);C=np.tile(d,n);Y=np.tile(label,n)
    B=np.column_stack([np.ones(len(X)),X])
    beta=np.linalg.solve(B.T@(C[:,None]*B)/n+.1*np.eye(p+1),B.T@(C*Y)/n)
    return m,s,w,beta
def predict(a,model):
    m,s,w,beta=model
    x=(a-m)/s
    return sc.forward(x,w)[0][:,0],beta[0]+x@beta[1:]
def fit_models(s,eps,lam,total=6144,extended=False):
    models={}
    # Nominal detector output scale, fixed before this run.
    c=.25*lam**2*eps/.06
    for law in ('independent','pair','triple'):
        x=generate(s,eps,lam,law,total)
        _,sets=feature_sets(x,eps,lam)
        for name in sets:
            key=name+'_'+law
            models[key]=(name,train(sets[name],law,s+9000,c))
            if name in ('score','raw','wide') or extended:
                models[key+'_logistic']=(name,train(sets[name],law,s+9000,c,loss='logistic'))
    return models
def evaluate(y,eps,lam,models):
    out,sets=feature_sets(y[:,None],eps,lam)
    for key,(name,model) in models.items():
        a,b=predict(sets[name][:,0],model)
        out[key]=a
        if not key.endswith('logistic'):out[key+'_ridge']=b
    return out
def verify():
    g=np.random.default_rng(781000000)
    x=g.normal(size=(42,3,6))
    w=sc.init(6,9,1,g)
    d,l=target('triple')
    result={}
    for loss in ('square','logistic'):
        def run(a):return gradients(x,a,d,l,.25,loss)
        v,gs=run(w)
        errs=[]
        for i in range(6):
            u=[g.normal(size=b.shape) for b in w]
            def L(t):return run([a+t*b for a,b in zip(w,u)])[0]
            p=sum((a*b).sum() for a,b in zip(gs,u))
            errs.append(abs(p-(L(1.e-6)-L(-1.e-6))/2.e-6))
        result[loss]=max(errs)
    # Independent direct signed sum over four positive strength nodes.
    p=sa.draw(64,781000200,.06,.5,'on')[:,0]
    comp=components(p,.06)
    ll,_,_=projected(comp,.06,.5)
    h,parts=reduce_cells(comp,'split')
    b,w=np.polynomial.legendre.leggauss(4)
    terms=[]
    for v,G in parts:
        for k,weight in zip(.06*.5*(.62+.34*b),w/2):
            for s in (-1.,1.):
                q=np.column_stack([np.ones(len(h)),-s*k*h.real,-s*k*h.imag])
                r=np.einsum('ni,nij,nj->n',q,G,q)-G[:,0,0]
                terms.append(v+np.log(weight*.5)-.5*r)
    ref=logsumexp(np.stack(terms),axis=0)-logsumexp(np.stack([v for v,G in parts]),axis=0)
    result['log_ratio']=abs(ref-ll).max()
    assert max(result.values())<2.e-8
    print(result);record('sensor_score_check',result)
if __name__=='__main__':sa.verify();verify()
