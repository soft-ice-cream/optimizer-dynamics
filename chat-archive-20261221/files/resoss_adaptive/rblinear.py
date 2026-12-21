"""Convex natural-parameter corrections to a two-clock working likelihood."""
from rbnet import *
def design(x,cfg,degree):
    o,e=pr.transform(x,cfg)
    b=np.column_stack([np.ones(len(o)),e])
    M=np.zeros((len(o),degree,sum(o.shape[1] if j%2==0 else b.shape[1] for j in range(degree))))
    start=0
    for j in range(degree):
        v=o if j%2==0 else b
        M[:,j,start:start+v.shape[1]]=v
        start+=v.shape[1]
    return M
def train(d,key,degree=2,reg=.03,steps=3):
    cfg=pr.norm(d['y'])
    c=pn.analytic_coeff(d['y'])
    n=len(c)
    target=d['label_'+key][:,:degree]
    amp=float(d['amp'])
    M=design(d['y'],cfg,degree)
    z,w=pn.grid(32);P=pn.leg(z,degree)
    pri=base(c,np.broadcast_to(z,(n,len(z))),amp)+np.log(w)
    b=np.zeros(M.shape[-1])
    pair=(P[:,:,None]*P[:,None,:]).reshape(len(z),-1)
    F=M.reshape(-1,len(b))
    loss=lambda x:float(np.mean(logsumexp(pri+(F@x).reshape(n,degree)@P.T,axis=1)-np.sum((F@x).reshape(n,degree)*target,1))+.5*reg*(x@x))
    for _ in range(steps):
        probs=softmax(pri+(F@b).reshape(n,degree)@P.T,axis=1)
        center=probs@P
        cov=(probs@pair).reshape(n,degree,degree)-center[...,None]*center[:,None,:]
        g=F.T@(center-target).ravel()/n+reg*b
        A=F.T@(cov@M).reshape(-1,len(b))/n+reg*np.eye(len(b))
        u=np.linalg.solve(A,g)
        rate=1.
        prev=loss(b)
        while loss(b-rate*u)>prev+1.e-12 and rate>1.e-4:
            rate*=.5
        b-=rate*u
    return dict(**cfg,b=b,key=key,reg=reg,degree=degree,steps=steps,amp=amp)
def coefficients(x,cfg):
    c=pn.analytic_coeff(x)
    M=design(x,cfg,int(cfg['degree']))
    return c,M@cfg['b']
def evaluate_linear(test,cfg,nodes=48,details=False):
    c,b=coefficients(test['y'],cfg)
    amp=float(test['amp']); t=test['theta']/amp
    z,w=pn.grid(nodes)
    phi=at(np.broadcast_to(z,(len(t),nodes)),c,b,amp)+np.log(w)
    val=at(t[:,None],c,b,amp)[:,0]-logsumexp(phi,axis=1)
    if not details:return val
    tt=.5*(1.+t[:,None])*(1.+z)-1.
    F=.5*(1.+t)*np.exp(logsumexp(at(tt,c,b,amp)+np.log(w),axis=1)-logsumexp(phi,axis=1))
    mu=amp*(softmax(phi,axis=1)@z)
    if F.min()<-1.e-6 or F.max()>1.000001:raise ArithmeticError('Bad CDF')
    return np.stack([val,F,mu],1)
def devlinear():
    out=[]
    for m in (3,2,1):
        test=load(dev(m,-1))
        ref=evaluate(test,None).mean()
        c=pn.analytic_coeff(test['y'])
        z,w=pn.grid(48)
        t=test['theta']/AMP
        p=base(c,np.broadcast_to(z,(len(t),len(z))),AMP)+np.log(w)
        offset=base(c,t[:,None])[:,0]
        for j in range(4):
            data=load(dev(m,j))
            for key in ('hard','rb','prior','local','rblocal','teacher'):
                for reg in (.003,.01,.03,.1,.3):
                    start=time.perf_counter()
                    cfg=train(data,key,reg=reg)
                    elapsed=time.perf_counter()-start
                    b=coefficients(test['y'],cfg)[1]
                    val=(offset+(pn.leg(t,2)*b).sum(1)-logsumexp(p+b@pn.leg(z,2).T,1)).mean()
                    if key=='local' and reg==.03:assert abs(evaluate_linear(test,cfg).mean()-val)<1.e-9
                    out.append(dict(m=m,j=j,key=key,reg=reg,seconds=elapsed,score=val,diff=val-ref))
            save('rblinear_dev',out)
        print(m,[(k,[round(float(np.mean([s['diff']for s in out if s['reg']==r and s['m']==m and s['key']==k])),6)
                    for r in (.003,.01,.03,.1,.3)]) for k in ('hard','rb','prior','local','rblocal','teacher')],flush=True)
if __name__=='__main__':devlinear()
