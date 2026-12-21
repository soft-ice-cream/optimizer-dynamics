"""Local displacement-response coordinates for learning from measured null records only."""
from five_net import *
from node_graph import graph_system,edge_posterior
from scipy.special import logsumexp
from functools import lru_cache
D0=len(C)
V2=np.column_stack([-C[:,1],C[:,0]])
B=np.linalg.solve(AM.T@AM,AM.T)
I2=np.eye(2)
PR=C@C.T/M+AM@B
CLOCK=(.5**2+.5*1.75+1.75**2)/3.
def col(x):return x[...,None]
def mat(x,y):return (x@y[...,None])[...,0]
def outer(x):return x[...,None]*x[...,None,:]
def encode_stat(y):
    z=y.reshape(len(y),-1)
    if z.shape[1]!=D0 or not np.isfinite(z).all():raise ValueError('Require finite 192 sample displacements.')
    x=z@C/M
    w=z@B.T
    R=np.maximum(0.,np.sum(z*z,1)-M*np.sum(x*x,1)-np.sum(w*(w@(AM.T@AM)),1))/(D0-4)
    return np.column_stack([x,w,R])
def rotate(x):
    r=np.maximum(np.linalg.norm(x,axis=-1),1.e-12)
    n=x/r[...,None]
    return np.stack([n,np.stack([-n[...,1],n[...,0]],-1)],-2)
@lru_cache(None)
def operators():
    # All outputs are fixed 2 x 2 matrices or linear maps on 2 x 2 matrices.
    k=TIME[::2]
    l=k[:,None]-TIME[None,:]
    G=(l>0)*np.sin(OMEGA*l)
    P0=np.column_stack([-V[:,1],V[:,0]])
    drift=-2./S*G@P0
    clk=-.5*(k/S)[:,None]*C
    detuning=(k/S)[:,None]*V2
    thermal=4./S*G@G.T
    W=np.minimum(k[:,None],k[None,:])/S
    R=(np.eye(D0)-PR)/(D0-4)
    def transfer(D):return B@D@B.T
    def power(D):return float((R*D).sum())
    def array(D):return np.einsum('ti,sj->ijts',D,D)
    def map_cov(Q):return np.einsum('at,ijts,bs->ijab',B,Q,B),np.einsum('ts,ijts->ij',R,Q)
    return dict(damp=B@drift,clock=B@clk,det=B@detuning,heat=transfer(thermal),
                heatR=power(thermal),ang=map_cov(W*array(V2)),temp=B@B.T,
                detR=np.einsum('ts,ijts->ij',R,array(detuning)))
def basis_law(raw,eps,sub=True):
    x=raw[:,:2]
    w=raw[:,2:4]
    v=raw[:,4]
    p=operators()
    R=rotate(x)
    xx=outer(x)
    dyn=eps*RH*p['heat']+eps*CLOCK*np.einsum('bij,ijac->bac',xx,p['ang'][0])
    det=outer(x@p['det'].T)
    dyn+=eps**2*(1.3**2/3.)*det
    gain=eps*RH*p['heatR']+np.einsum('bij,ij->b',xx,eps*CLOCK*p['ang'][1]+eps**2*(1.3**2/3.)*p['detR'])
    sigma=np.clip(v-gain if sub else v,P*.018**2,P*.16**2)
    Q=dyn+sigma[:,None,None]*p['temp']
    # The fixed-initial conditional mean has both damping and a clock dephasing term.
    mean=eps*mat(GAM*p['damp']+CLOCK*p['clock'],x)
    local=R@Q@R.swapaxes(-1,-2)
    L=np.linalg.cholesky(local+1.e-14*np.eye(2))
    W=np.linalg.solve(L,R)
    L0=np.log(np.maximum(v,1.e-10))
    r=np.linalg.norm(x,axis=1)
    noise=np.sqrt(sigma/M)
    a=np.column_stack([L0,np.log(sigma),r,r**2,np.log(L[:,0,0]),np.log(L[:,1,1]),
                       np.tanh((r-RLO)/(4*noise)),np.tanh((RHI-r)/(4*noise))])
    return dict(feature=a,w=w,x=x,t=mat(W,w),mean=mat(W,mean),W=W,prior=Q,rho=sigma,
                shot=raw[:,4],rot=R,gain=gain)
def estimate(y,eps):
    return basis_law(encode_stat(y),eps)
def law(x,kind):
    n=len(x['w'])
    if kind=='center':m=np.zeros((n,2))
    elif kind=='physical':m=x['mean']
    else:raise KeyError(kind)
    return np.zeros((n,1)),m[:,None],np.broadcast_to(I2,(n,1,2,2))
def response(x,mixture):
    lw,mu,R=mixture
    h=x['t'][:,None]-mu
    t=mat(R,h)
    p=lw+.5*np.linalg.slogdet(R)[1]-.5*np.sum(t*h,-1)
    probs=np.exp(p-logsumexp(p,1,keepdims=True))
    avg=lambda a:np.einsum('bk,bk...->b...',probs,a)
    r=avg(t)
    Q=avg(R)
    obs=Q-avg(outer(t))+outer(r)
    w=x['W'];v=w.swapaxes(-1,-2)
    return mat(v,r),v@Q@w,v@obs@w
def coefficients(x,mix,n,observed=False):
    q,Q,H=response(x,mix)
    y=x['x'].reshape(-1,n,2)
    r=q.reshape(-1,n,2)
    return form(y,r,(H if observed else Q).reshape(-1,n,2,2))
def form(y,r,Q):
    from node_graph import line_graph
    n=y.shape[1]
    i,j,edges,neighbors,idx=line_graph(n)
    s=r@y.swapaxes(-1,-2)
    u=s[:,i,j]+s[:,j,i]
    g=y[:,neighbors]
    a=g@Q@g.swapaxes(-1,-2)
    v=np.zeros((len(y),len(i),len(i)))
    for k in range(n):
        h=edges[k]
        v[:,h[:,None],h[None,:]]+=a[:,k]
    return u,.5*(v+v.swapaxes(1,2))
def check():
    ng=np.random.default_rng(1155000000);n=5
    y=ng.normal(size=(64*n,12,16));z=y.reshape(-1,D0)
    x=estimate(y,.00375)
    err=dict(op=abs(B@AM-I2).max(),null=abs(B@C).max(),res=abs(PR@PR-PR).max())
    err['residual']=abs(x['shot']-np.mean((z-z@PR)**2,axis=1)*(D0/(D0-4))).max()
    shift=ng.standard_normal((len(z),2))
    a=estimate((z+shift@AM.T).reshape(y.shape),.00375)
    err['shift']=abs(a['w']-x['w']-shift).max()
    err['covariate']=abs(a['feature']-x['feature']).max()
    law0=law(x,'physical')
    q,Q,H=response(x,law0)
    err['inverse']=abs(Q-np.linalg.inv(x['prior']+1.e-14*I2)).max()
    s,B0=coefficients(x,law0,n)
    # Direct density change with the projected forcing.
    A0=bernoulli(len(y)//n,n,1155001000)
    edge=A0[:,*edge_indices(n)]
    v=(A0@x['x'].reshape(-1,n,2)).reshape(-1,2)
    r=x['t']-x['mean']
    un=.5*((r**2-(r-mat(x['W'],v))**2).sum(1)).reshape(-1,n).sum(1)
    vr=(s*edge).sum(1)-.5*np.einsum('bi,bij,bj->b',edge,B0,edge)
    err['response_relative']=abs(un-vr).max()/(1.+np.max(abs(vr)))
    print(err,flush=True);assert max(err.values())<1.e-7
    record('slope_check',err)
if __name__=='__main__':check()
