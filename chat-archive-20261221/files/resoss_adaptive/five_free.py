"""Observation-only radial score matching for free, uncoupled releases.
No graph, heat, clock, initial condition or sensor-variance labels enter fit().
"""
from common import *
import five_risk as fr
import five_net as fn
import five_oracle as fo
import node_physics as phys
from scipy.special import expit
M,K=fr.M,fr.K
def basis(r,d,model,deriv=True):
    # Product features of the amplitude and log residual scale. Soft widths
    # encode that Gaussian smoothing broadens sharp radial boundaries.
    s2=d/(K*M)
    t=np.log(s2)
    v=s2[:,None]+model['width']**2
    dx=r[:,None]-model['center']
    u=dx/np.sqrt(v)
    w=np.exp(-.5*u*u)
    p=np.column_stack([np.ones(len(r)),w,u*w])
    t1=(t-model['mean'])/model['sd']
    q=np.column_stack([np.ones(len(r)),t1])
    def prod(a,b):return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)
    # Additional narrow transitions for sensor floor and ceiling, no r information.
    cr=(t[:,None]-model['cp'])/.22
    h=expit(cr)
    features=np.column_stack([prod(p,q),h])
    if not deriv:return features
    grad=np.column_stack([np.zeros(len(r)),-u*w/np.sqrt(v),(1-u*u)*w/np.sqrt(v)])
    rot=-(s2[:,None]/(2*v))*dx
    dr=np.column_stack([prod(grad,q),np.zeros_like(h)])
    dt=np.column_stack([prod(grad*np.column_stack([np.zeros(len(r)),rot,rot]),q)+
        prod(p,np.broadcast_to([0.,1/model['sd']],q.shape)),h*(1-h)/.22])
    return features,dr,dt
def fit(y,modes=15,ridge=.005):
    r,d=fr.extract(y)[:2]
    s2=d/(K*M)
    t=np.log(s2)
    # Set the feature grid once from empirical quantiles. The Stein identity
    # below is a population identity for fixed functions, not training optimism.
    g=np.r_[.005,.015,.035,np.linspace(.1,.9,modes),.965,.985,.995]
    centers=np.quantile(r,g)
    centers2=np.quantile(r,[.1,.3,.5,.7,.9])
    model=dict(center=np.r_[centers,centers2],width=np.r_[np.full(len(centers),.013),np.full(5,.15)],
               mean=t.mean(),sd=max(.2,t.std()),cp=np.quantile(t,[.003,.02,.1,.4,.7,.9,.977,.997]),
               ridge=ridge,task='free')
    a,ar,at=basis(r,d,model)
    def solve(weight,target,lam):
        w=weight/weight.sum()
        mat=a.T@(w[:,None]*a)+lam*np.eye(a.shape[1])
        return np.linalg.solve(mat,w@target)
    s=np.sqrt(s2)
    # r_hat = b*Z^T Y + c*F unit(x), with b = (1-2/k + h_b)/(D/k), c=h_c/sqrt(M D/k).
    model['hb']=solve(1/s2,2*at/K,ridge*3)
    model['hc']=solve(1/s2,s[:,None]*(ar+a/np.maximum(r,1.e-12)[:,None]),ridge)
    # Angular averaging reduces the Stein correction to a radial derivative.
    # The beta(k/2,1) thinning integral uses Gaussian quadrature of the log variable.
    from numpy.polynomial.laguerre import laggauss
    z,w=laggauss(5)
    grad=0.
    for value,wt in zip(z,w):
        u=np.exp(-2*value/K)
        f,g,_=basis(r,u*d,model)
        grad=grad-wt*np.sqrt(u)*(g+f/np.maximum(r,1.e-12)[:,None])
    model['ha']=solve(s2,s[:,None]*grad,ridge)
    return model
def coefficients(r,d,model):
    def run(x,z):return basis(x,z,model,False)@np.column_stack([model['ha'],model['hb'],model['hc']])
    a,b,c=np.concatenate([run(r[i:i+4096],d[i:i+4096]) for i in range(0,len(r),4096)]).T
    s=np.sqrt(d/(M*K))
    return r+s*a,np.zeros_like(r),(K-2+K*b)/d,c/(M*s)
def predict(y,model):
    obs=fr.extract(y)
    return fr.signed_factor(obs,coefficients(*obs[:2],model))
def components(m,n,seed,eps,prior):
    p=phys.parameters(m,n,seed,eps)
    if prior=='base':return p
    if prior=='rings':
        # Controlled-energy releases with two settings, independent free phase.
        g=np.random.default_rng(seed+3)
        old=np.hypot(p['q0'],p['p0'])
        b=g.random(old.shape)<.55
        rad=np.where(b,1.13,1.77)
        p['q0']*=rad/old;p['p0']*=rad/old
    elif prior=='flat_sigma':p['sigma'].fill(.085)
    elif prior=='mixed':
        g=np.random.default_rng(seed+3)
        old=np.hypot(p['q0'],p['p0'])
        b=g.random(old.shape)<.55
        rad=np.clip(g.normal(np.where(b,1.16,1.75),np.where(b,.035,.08)),.92,1.99)
        p['q0']*=rad/old;p['p0']*=rad/old
        p['sigma']*=np.where(b,.6,1.15)
    else:raise ValueError(prior)
    return p
def uncoupled(m,seed,eps,prior,batch=512):
    if prior=='base':return phys.singletons(m,seed,eps,smoothed=True,batch=batch)
    import node_smoother as ns
    parts=[]
    for i in range(0,m,batch):
        s=seed+10*(i//batch)
        q=components(min(batch,m-i),1,s,eps,prior)
        atoms=phys.randoms(q,s+1)
        y,u=phys.integrate(q,atoms)
        x=[q[key][:,0] for key in ('q0','p0','a','b','sigma')]
        a,g=ns.smooth(y[:,0],atoms[1][:,:,0].T,*x,q['h'])
        parts.append(dict(y=y[:,0],m=u[:,0],u=phys.label(q,atoms[0])[:,0],sm=a,su=g))
    return {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
def verify():
    y=fo._draw(1024,1290010000)
    model=fit(y)
    r,d=fr.extract(y)[:2]
    a,g,t=basis(r,d,model)
    h=1.e-6
    grad=(basis(r+h,d,model,False)-basis(r-h,d,model,False))/(2*h)
    der=(basis(r,d*np.exp(h),model,False)-basis(r,d*np.exp(-h),model,False))/(2*h)
    dx=predict(y,model);dy=predict(-y,model)
    out=dict(grad=abs(g-grad).max(),dt=abs(t-der).max(),odd=max(abs(x+y).max()for x,y in zip(dx,dy)))
    assert max(out.values())<1.e-5
    print(out);record('five_free_check',out)
def study():
    out=[]
    for a,prior in enumerate(('base','rings','mixed','flat_sigma')):
        for j,eps in enumerate((.06/65536,.06/256,.06/16,.06)):
            s=1290100000+100000*a+20000*j
            u=uncoupled(4096,s,eps,prior)
            v=uncoupled(8192,s+5000,eps,prior)
            truth=fn.empty_truth(v,eps)
            y=v['y']
            old=fn.blocks(y,eps)
            models={'instant':(fn.column(old['z']),fn.column(old['u'])/eps)}
            for key in ('mills','proxy','bayes'):
                models[key]=fr.values(y,key)
            for num in [7,15,31]:
                for ridge in [.0003,.005,.03]:
                    model=fit(u['y'],num,ridge)
                    models[f'rbf{num}_{ridge}']=predict(y,model)
            for name,f in models.items():
                out.append(dict(eps=eps,prior=prior,name=name,**fn.efficiency(f,truth)))
            save("five_free_dev",out)
            print(prior,eps,[round(float(k['signed']),1) for k in out[-len(models):]],flush=True)
if __name__=='__main__':verify();study()
