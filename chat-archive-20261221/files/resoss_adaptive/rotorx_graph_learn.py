"""Fit a common first harmonic in the covariance response to actuator rotation."""
from rotorx_resonant_data import *
import rotorx_graph as graph
import rotorx_shared_learn as old
NODES,MASS=old.NODES,old.MASS
def action(u,q,m,sign):
    # Fixed applied power scales and a lagged pair of Brownian quadratures.
    a=1.+.6*u;b=1.+.35*np.cos(np.pi*u)
    v=q/a;w=m*m*q/b
    rho=.82*sign*np.cos(np.pi*u)
    c=rho*np.sqrt(v*w)
    return a,b,v,w,c,rho
def truth(u,q,m,sign,law,kind):
    if kind!='action':return target(u,q,m,sign,kind,law)
    a,b,v,w,c,rho=action(u,q,m,sign)
    return a*b*np.exp(-m*v-w)*np.expm1(c)
def sample(n,m,rng,q,noise,law,sign,kind,p=4):
    if kind!='action':return model(n,m,rng,q,noise,law,sign,kind,p)
    if law not in ('white','colored','improper'):raise ValueError(law)
    u=rng.uniform(-1.,1.,n)
    a,b,v,w,c,rho=action(u,q,m,sign)
    # Measurement gains vary independently across trials, with unit mean power.
    gains=char(rng.uniform(-np.pi,np.pi,size=(n,2,p)))/np.sqrt(p)
    strength=np.exp(.14*rng.normal(size=(n,2))-.14**2)
    drift=1.6*rng.uniform(-1.,1.,n)
    W=rng.normal(size=(n,H));U=rng.normal(size=W.shape)
    x=drift[:,None]+np.sqrt(v[:,None])*W
    y=m*drift[:,None]+np.sqrt(w[:,None])*(rho[:,None]*W+np.sqrt(1.-rho[:,None]**2)*U)
    common=ar(rng,np.full(n,.78))
    eta=noise*(1.+.4*u)
    def wave(steps,power,j):
        phase=rng.uniform(-np.pi,np.pi,size=(n,1))+np.cumsum(steps,axis=1)
        g=gains[:,j,None,:]
        z=g*char(phase)[...,None]*(np.sqrt(power)*strength[:,j])[:,None,None]
        noise0=gaussian(rng,z.shape)/np.sqrt(p)
        if law!='white':
            r=common.conj()if j==1 and law=='improper'else common
            noise0=.5*noise0+r[...,None]*g
        return z+eta[:,None,None]*noise0
    return u,wave(x,a,0),wave(y,b,1)
def bases(u,kind):
    if kind!='action':return old.basis(u)
    wave=np.pi*u
    return np.column_stack([np.ones(len(u)),np.cos(wave),np.sin(wave),u,np.cos(2.*wave),np.sin(2.*wave)])
def rivals(x,y,m):
    h=x.shape[1]
    a=old.tools(x,y,m)
    z=graph.evaluate(x,y,m)
    power=lambda x:np.mean(np.sum(abs(x)**2,axis=2),axis=1)
    coherent=lambda x:abs(links(x,1).sum(2).mean(1))
    total=power(x)*power(y)
    signal=coherent(x)*coherent(y)
    for k in ('interleaved','phase','phase_physical'):
        a[k+'_power']=a[k]*total
        a[k+'_coherent']=a[k]*signal
    a['response']=a.pop('responses')
    a['full']=np.column_stack([z[k]for k in sorted(z)])
    return {**a,**z}
def observe(n,m,q,noise,law,kind,sign,seed):
    rng=np.random.default_rng(seed)
    observations=[]
    for sl in parts(n,256):
        u,x,y=sample(sl.stop-sl.start,m,rng,q,noise,law,sign,kind)
        a=rivals(x,y,m)
        observations.append(dict(u=u,**a))
    v=mixed(observations)
    u=v.pop('u')
    C=v.pop('response')
    for mode in ('physical_fit','ordinary_fit','flat_fit'):v[mode]=old.crossfit(C,m,H,mode)
    C=v.pop('full')
    v['aggregate']=old.crossfit(C,m,H,'ordinary_fit')
    v['aggregate_loose']=old.crossfit(C,m,H,'flat_fit')
    if not np.isfinite(np.array(list(v.values()))).all():raise ArithmeticError
    return u,v
def fit(u,y,kind,nets,seed):
    names=list(y)
    X=bases(u,kind);F=bases(NODES,kind)
    R=np.column_stack([y[k]for k in names])
    C=np.linalg.solve(X.T@X+len(X)*.00001*np.eye(X.shape[1]),X.T@R)
    p=dict(zip(names,(F@C).T))
    p['zero']=np.zeros(len(NODES))
    if nets:
        Y=np.column_stack([y[k]for k in nets])
        nn=old.fit_net(u,Y,NODES,seed)
        p.update({'net_'+k:v for k,v in zip(nets,nn.T)})
    return p
def trial(n,m,q,noise,law,kind,sign,seed,nets=()):
    u,y=observe(n,m,q,noise,law,kind,sign,seed)
    yz=fit(u,y,kind,nets,seed)
    target0=truth(NODES,q,m,sign,law,kind)
    return {k:MASS@((v-target0)**2)for k,v in yz.items()}
PILOT=(('white',.01,.04,'mixed'),('colored',.01,.2,'mixed'),('colored',.06,.15,'mixed'),
       ('window',.03,.15,'mixed'),('white',.015,.1,'action'),('colored',.015,.1,'action'),
       ('colored',.015,.3,'action'),('colored',.06,.15,'action'),('improper',.01,.35,'action'))
def pilot():
    rows=[]
    for m in (2,3,4):
        for j,(law,q,noise,kind)in enumerate(PILOT):
            start=time.perf_counter()
            v=[]
            for i in range(10):
                seed=2316210000+1000*m+20*j+i
                v.append(trial(1024,m,q,noise,law,kind,2*(i%2)-1,seed))
            a={k:np.mean([p[k]for p in v])for k in v[0]}
            for k,x in a.items():rows.append(dict(m=m,case=j,law=law,q=q,noise=noise,kind=kind,key=k,risk=x))
            print(m,j,round(time.perf_counter()-start,1),sorted(a,key=a.get)[:3],
                'ratios',*[round(a['full_balanced']/a[k],2)for k in ('physical','phase_physical','interleaved','aggregate')],flush=True)
    write('graph_pilot',rows)
if __name__=='__main__':pilot()
