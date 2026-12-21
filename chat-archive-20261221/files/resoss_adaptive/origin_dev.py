"""Check the initial-intercept loss and alternative directional labels."""
from origin import *
from counterexample_joint import labels as joint
from period_tangent_bound import generate
def signal(y,m,tau,noise=None):
    # Measurement-dominated observable score, with a plug-in noise floor.
    n,K=y.shape[:2]
    z=y.mean(1)
    r=z[:,0];s=z[:,1]
    R=1j*2.**(-.5*(m+1))*np.column_stack([m*r.conj()**(m-1)*s,r**m])
    if noise is None:
        sigma=np.clip(((abs(y-z[:,None])**2).sum(1)*.5/(K-1)),.018**2,.16**2)
    else:sigma=noise**2
    tt=tau*(np.arange(K)-.5*(K-1))/K
    w=np.einsum('t,nti->ni',tt,y)
    return np.sum((R.conj()*w).real/sigma,axis=1)
def collect(m,K,tau,n,seed,all_labels=True,zero=False,retain=False):
    bag=[]
    b=min(256,8192//K)
    for j in range(0,n,b):
        l=min(n-j,b)
        d=draws(l,K,m,seed+j//b)
        t=np.zeros(l)if zero else np.random.default_rng(seed+2000+j//b).uniform(-.8,.8,l)
        y,out=labels(d,m,t,tau,details=True)
        vals=dict(free=out[:,0],frozen=out[:,6],free_sensor=out[:,4],div=out[:,1])
        if retain:vals.update(y=y,theta=t,sig=d[6])
        for md in ('half','fixed','none'):
            vals[md]=labels(d,m,t,tau,md)[1]
        vals['score']=signal(y,m,tau)
        vals['score_sig']=signal(y,m,tau,d[6])
        if all_labels:
            _,z,_=joint(d,m,t,tau)
            vals.update(path=z['path'],heat=z['force'],joint=z['force_clock'])
            vals['all']=generate(d,m,t,tau,mode='all')[1]
        R=fields(d,m,tau)['R']
        vals['truth']=(abs(R)**2/d[6]**2).sum(1)*K*tau**2/12.
        bag.append(vals)
    return {k:np.concatenate([q[k]for q in bag])for k in bag[0]}
def pilot():
    rows=[]
    for j,(K,la) in enumerate([(12,.00005),(12,.001),(12,.01),(12,.1),(12,1.),(12,8.64),
                                (96,.00005),(96,.001),(96,.01),(96,.1),(96,1.),(384,.001)]):
        m=3
        d=collect(m,K,la/K,2048 if K<=96 else 1024,1900100000+j*10000,all_labels=True,zero=True)
        ref=np.mean(d['truth'])
        denom=np.mean(d['all']**2)
        print(K,la,'known/free',round(denom/ref,3),[(k,round(float((x*x).mean()/denom),4))for k,x in d.items()if k in
              ('free','fixed','half','none','score','score_sig','joint','heat')],flush=True)
        for k,x in d.items():
            if k=='truth':continue
            y=d['score_sig']
            rows.append(dict(m=m,K=K,la=la,key=k,n=len(x),second=np.mean(x*x),ratio=np.mean(x*x)/denom,
                          local=np.mean(x*x)/ref,gain=np.mean(2.*x*y-y*y)/ref,error=np.mean((x-y)**2)/ref))
        save('origin_dev',rows)
if __name__=='__main__':pilot()
