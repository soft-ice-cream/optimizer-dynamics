"""Independent forward density and coupled inverse checks for endpoint maps."""
from common import np,save
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from scipy.special import logsumexp
import ends_geo_pf_map as trans
from ends_geo_pf_map import chart,dual

def check_one(m,K,c,clock,seed,iters,rotation):
    tau=c/K
    data=draws(4,K,m,seed,tau,clock)
    rng=np.random.default_rng(seed+1)
    y,M,truth,old=trans.anchor(data,m,tau,rng,'prior')
    state=chart.prepare(y,m,tau)
    b=trans.particles(state,rng,truth=truth,count=3,pool=4,replay=True,iterations=iters,
                      rotation=rotation)
    s=b['s'];x=b['x'];X=b['X'];C=b['C'];ids=b['owner']
    # Independent full normalized endpoint proposal density and a fresh
    # production microstep evolution with no artificial sensor draw.
    val=[];tilt=[]
    for t in range(2):
        sign=np.full(len(s),1.-2.*t)
        guide=(iters,1.) if iters else None
        a=dual._endpoint(state,ids,s,sign,rng,x=x[:,t],xi=X[:,:,t],clk=C[:,:,t],recenter=guide)
        d=dual.package(x[:,t],s,X[:,:,t],C[:,:,t],m)
        pred=simulate(d,m,AMP*sign,tau)[0]
        e=np.sum(abs((y[ids]-pred)/s[:,None,7:])**2,axis=(1,2))
        val.append(a['logA']-.5*e)
        tilt.append(a['logZ'])
    v=np.stack(val,axis=1);z=np.stack(tilt,axis=1)
    joint=v+z-logsumexp(z,axis=1,keepdims=True)
    ref=b['Z']+logsumexp(joint,axis=1)
    odd=.5*(joint[:,0]-joint[:,1])
    err=np.max(abs(ref-b['logw'].ravel()))
    post=np.max(abs(np.tanh(odd)-b['signs'].ravel()))
    # The opposite endpoint, treated as a new retained path, must
    # regenerate the original in both value and posterior probability.
    i=np.arange(0,len(s),3)
    t=(truth['s']>0.).astype(int)
    alt=dict(slots=s[i],x=x[i,t],s=-truth['s'],xi=X[i,:,t],clk=C[i,:,t])
    a=trans.particles(state,rng,truth=alt,count=1,replay=True,iterations=iters,rotation=rotation)
    inv=max(np.max(abs(a['X']-X[i])),np.max(abs(a['C']-C[i])),np.max(abs(a['x']-x[i])))
    symmetry=np.max(abs(a['raw']-b['raw']))
    assert max(err,post,inv,symmetry)<1.e-7,(m,K,c,seed,err,post,inv,symmetry)
    return dict(m=m,K=K,c=c,clock=clock,iterations=iters,rotation=rotation,seed=seed,
                density=err,posterior=post,inverse=inv,symmetry=symmetry)

def check():
    rows=[]
    for i,(K,c)in enumerate(((12,.03),(12,.36),(12,1.),(12,8.64),(48,1.))):
        for m in (1,2,3):
            for j,clock in enumerate(('independent','shared')):
                for a,(iters,rotation)in enumerate(((0,1.),(1,1.),(2,-1.))):
                    seed=3008420000+1000*i+100*m+10*j+2*a
                    rows.append(check_one(m,K,c,clock,seed,iters,rotation))
    save('ends_geo_pf_map_check',rows)
    print({k:max(v[k]for v in rows)for k in ('density','posterior','inverse','symmetry')})
if __name__=='__main__':check()
