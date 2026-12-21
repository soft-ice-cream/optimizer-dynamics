"""Graph inference from projected near-resonant response factors. No latent parameter input."""
from node_features import *
from scipy.special import logsumexp, logit
D=2*T
def column(z):
    return real(z).reshape(*z.shape[:-1],-1)
def tr(a):return a.swapaxes(-1,-2)
def maps(z):
    """Complex multiplication by each unit, in consecutive real-imaginary coordinates."""
    r=np.zeros((len(z),D,D))
    i=np.arange(T)*2
    r[:,i,i]=r[:,i+1,i+1]=z.real
    r[:,i,i+1]=-z.imag
    r[:,i+1,i]=z.imag
    return r
def feature_precision(y,eps):
    """Approximate edge response with instantaneous radial and angular covariance."""
    data=estimate(y,eps);v=data['v'];a=data['a']
    mid=v[:,:-1]*np.exp(.5j*a)
    B=np.eye(T-1,T)+np.eye(T-1,T,k=1)
    c=real(mid)*(.25*eps)
    F=np.stack([c[...,1],-c[...,0]],-1)
    def mat(u):return (u[:,:,None,:]*B[None,:,:,None]).reshape(len(a),T-1,D)
    f=mat(F);g=mat(c)
    H=tr(f)@np.linalg.solve(data['Q'],f)+tr(g)@np.linalg.solve(data['QT'],g)
    return H
def precision(y,eps,batch=256):
    return np.concatenate([feature_precision(y[i:i+batch],eps) for i in range(0,len(y),batch)])
@lru_cache(None)
def line_graph(n):
    i,j=edge_indices(n)
    e=len(i)
    one=[];two=[];three=[]
    for node in range(n):
        m=np.flatnonzero((i==node)|(j==node))
        neighbors=np.where(i[m]==node,j[m],i[m])
        one.append(m);two.append(neighbors);three.append(np.full(n-1,node))
    return i,j,np.array(one),np.array(two),np.array(three)
def exchange(a):
    return np.concatenate([a[...,D:],a[...,:D]],-1)
def graph_system(m,u,R):
    """Returns s and negative log Hessian B. R is [batch,node,24,24] or [batch,node,48,48]."""
    N,n=m.shape[:2]
    i,j,edges,neighbors,indices=line_graph(n)
    s=sym(m,u)
    if R.shape==(N,n,D,D):
        x=column(m)
        correction=0.
    elif R.shape==(N,n,2*D,2*D):
        x=np.concatenate([column(m),column(u)],axis=-1)
        # tr(K_i J K_j J), computed for all pairs in each graph.
        t=exchange(R)
        vals=t.reshape(N,n,-1)@tr(tr(t).reshape(N,n,-1))
        correction=vals[:,i,j]
    else:raise ValueError('Curvature matrix shape mismatch.')
    B=np.zeros((N,len(i),len(i)))
    local=x[:,neighbors]
    blocks=(local@R)@tr(local)
    for k in range(n):
        ids=edges[k]
        B[:,ids[:,None],ids[None,:]]+=blocks[:,k]
    ix=np.arange(len(i))
    B[:,ix,ix]-=correction
    return s,.5*(B+tr(B))
def factors(x,n):
    return x.reshape(-1,n,*x.shape[1:])
def build(x,n,H,mU=None):
    a,b=(x['z'],x['u'])if mU is None else mU
    return graph_system(factors(a,n),factors(b,n),factors(H,n))
def binary(s,Q,lam,prob=.5):
    h=logit(prob)+lam*s-.5*lam**2*np.diagonal(Q,axis1=-2,axis2=-1)
    E=len(h[0])
    J=-lam**2*Q*(1.-np.eye(E))
    return h,J
def edge_posterior(s,Q,lam,method='bp',prob=.5,steps=10,damp=.5,init_prior=False):
    h,J=binary(s,Q,lam,prob)
    if method=='diag':return h
    if method=='prior':return h+prob*J.sum(-1)
    if method=='mean':
        m=h+prob*J.sum(-1)
        for k in range(steps):
            m=(1.-damp)*m+damp*(h+(J@expit(m)[...,None])[...,0])
        return m
    if method=='bp':
        r=prob*J if init_prior else np.zeros_like(J)
        for k in range(steps):
            cav=(h+r.sum(axis=1))[:,:,None]-tr(r)
            r=(1.-damp)*r+damp*(np.logaddexp(0.,cav+J)-np.logaddexp(0.,cav))
        return h+r.sum(axis=1)
    if method=='exact':return exact(h,J)
    raise ValueError(method)
@lru_cache(None)
def patterns(E):
    if E>15:raise ValueError('Exhaustive reference restricted to <=15 edge variables.')
    a=(np.arange(2**E)[:,None]>>np.arange(E))%2
    return a.astype(float)
def exact(h,J,batch=64):
    a=patterns(h.shape[-1])
    Q=np.einsum('bi,bj->bij',a,a).reshape(len(a),-1)
    out=[]
    for i in range(0,len(h),batch):
        j=J[i:i+batch]
        v=h[i:i+batch]@a.T+.5*j.reshape(len(j),-1)@Q.T
        out.append(np.column_stack([logsumexp(v[:,e==1],1)-logsumexp(v[:,e==0],1) for e in a.T]))
    return np.concatenate(out)
def test(y,eps,n,model=None):
    f=blocks(y,eps);H=precision(y,eps)
    return build(f,n,H,None if model is None else infer(f,model))
def verify():
    g=np.random.default_rng(1148000000)
    err={}
    n=5;m=8
    y=singletons(n*m,1148000020)['y']
    x=blocks(y);H=precision(y,.06);s,Q=build(x,n,H)
    i,j=edge_indices(n)
    z=factors(x['z'],n)
    err['psd']=float(max(0.,-np.linalg.eigvalsh(Q).min()))
    err['sym']=float(abs(Q-tr(Q)).max())
    err['resp']=float(abs(s-compute((x['z'],x['u']),n)).max())
    a=estimate(y,.06)
    f=np.exp(.5j*a['a'])*a['v'][:,:-1]
    A=bernoulli(m,n,1148000050)
    v=A[:,i,j]
    z0=(A@z).reshape(-1,T)
    u=.25j*.06*f.conj()*(z0[:,1:]+z0[:,:-1])
    l=np.linalg.solve(a['Q'],u.real[...,None])[...,0]
    b=np.linalg.solve(a['QT'],u.imag[...,None])[...,0]
    score=np.sum(a['delta']*l+a['ang']*b,1).reshape(-1,n).sum(1)
    gram=np.sum(u.real*l+u.imag*b,1).reshape(-1,n).sum(1)
    err['matrix_score']=abs(score-(s*v).sum(1)).max()
    err['matrix_energy']=abs(gram-np.einsum('bi,bij,bj->b',v,Q,v)).max()
    R=np.zeros((len(y),2*D,2*D))
    R[:,:D,:D]=H
    err['pad']=abs(build(x,n,R)[1]-Q).max()
    U=g.normal(size=R.shape)
    R=R+.01*(U+tr(U))
    W=build(x,n,R)[1];Rs=factors(R,n)
    J=np.roll(np.eye(2*D),D,axis=0)
    M=factors(np.concatenate([column(x['z']),column(x['u'])],axis=-1),n)
    for b0 in range(m):
        D0=0.
        for a0 in range(n):
            r=A[b0,a0]@M[b0]
            D0+=r@Rs[b0,a0]@r
            for d0 in range(a0):
                D0-=A[b0,a0,d0]**2*np.trace(Rs[b0,a0]@J@Rs[b0,d0]@J)
        err['trace']=max(err.get('trace',0.),abs(v[b0]@W[b0]@v[b0]-D0))
    h=g.normal(size=(32,4))
    C=g.normal(size=(32,4,4))
    C=(C+tr(C))*(abs(np.arange(4)[:,None]-np.arange(4))==1)
    err['tree']=abs(edge_posterior(h,-C,1.,steps=5,damp=1.)-exact(h,C)).max()
    for name in ('bp','prior','mean','diag','exact'):
        err['zero'+name]=abs(edge_posterior(s,Q,0.,name,.23)-logit(.23)).max()
    print(err,flush=True)
    assert max(err.values())<1.e-9
    record('node_graph_check',err)
def pilot():
    from scipy.stats import rankdata
    rows=[]
    def row(y,t,name,case):
        rank=rankdata(t.ravel());m=y.sum()
        auc=(rank[y.ravel()>0].sum()-m*(m+1)*.5)/(m*(len(rank)-m))
        rows.append(dict(case=case,key=name,auc=auc,bce=np.logaddexp(0.,-(2*y-1)*t).mean(),
                         acc=((t>0)==y).mean(),std=t.std()))
    model={}
    for k in ['full','slow']:
        with np.load(ROOT/f'node_dev_{k}_1_mse_1.npz') as z:model[k]=dict(z)
    for c,(n,lam,eps) in enumerate([(5,.5,.06),(10,.5,.06),(5,1.,.06),(10,1.,.06),
                                   (5,.5,.015),(5,.125,.06)]):
        now=time.perf_counter()
        y,a=simulate(1024,n,1148100000+1000*c,eps,lam)
        y=y.reshape(-1,T,P)
        x=blocks(y,eps);R=precision(y,eps)
        for key,mu in [('analytic',None)]+[(k,infer(x,v)) for k,v in model.items()]:
            s,Q=build(x,n,R,mu)
            row(a,lam*s,key+'_first',c)
            for v in ['diag','prior','mean','bp']+(['exact'] if n==5 else []):
                row(a,edge_posterior(s,Q,lam,v),key+'_'+v,c)
        save('node_graph_dev',rows)
        print(c,round(time.perf_counter()-now,1),
              [(r['key'],round(float(r['auc']),3),round(float(r['bce']),3)) for r in rows
              if r['case']==c and ('analytic' in r['key'] or r['key'].endswith('bp'))],flush=True)
if __name__=='__main__':verify();pilot()
