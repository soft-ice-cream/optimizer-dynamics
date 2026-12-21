"""Independent Gaussian-conditioning, tangent and exact weak derivative checks."""
from origin_project import *
import period_flow_kernel as pf
import period_bounded as pb
import period_tangent_bound as pt
import origin_minimum as om
def dot(a,b):return np.sum(a*b,axis=(1,2,3))
def reference(data,m,t,tau,f):
    # Run the generic conditional Gaussian smoother on an auxiliary
    # trajectory with zero observed displacements and shifted initial state.
    v=f['v']
    init=(-np.sqrt(2.)*v.real,np.sqrt(2.)*v.imag)
    xi=np.zeros_like(data[7])
    a=init+data[2:7]+(xi,data[8],np.zeros_like(data[9]))
    y,_,_=pb.simulate(a,m,0.,tau)
    err=-np.stack([y.real,y.imag],-1)/data[6][:,None,:,None]
    ref=pf.fields(a[:-1]+(err,),m,0.,xi,tau)
    assert abs(ref.y).max()<1.e-8
    _,q,u=pb.simulate(data,m,t,tau)
    zero=np.zeros_like(q)
    d=pb._local(data[2],data[3],data[7],t,q,u,zero,zero,zero,zero,m,tau)[-1]
    return -dot(ref.uhat,data[7])-dot(ref.etahat,data[9])+t*dot(ref.qhat,d)-f['div']
def pointwise():
    rows=[]
    for m in (1,2,3):
        for K,tau in [(3,.007),(12,.72),(48,.018)]:
            seed=1901000000+m*100+K
            data=draws(80,K,m,seed)
            t=np.random.default_rng(seed+1000).uniform(-.8,.8,80)
            y,d=labels(data,m,t,tau)
            f=fields(data,m,tau)
            ref=reference(data,m,t,tau,f)
            a,old=pt.generate(data,m,t,tau,mode='all')
            _,cur=om.labels(data,m,t,tau,'none')
            err=dict(shift=abs(ref-d['initial']).max(),minimum=max(abs(old-cur)),obs=abs(y-a).max())
            assert max(err.values())<1.e-8,err
            print(m,K,err,flush=True)
            rows.append(dict(m=m,K=K,tau=tau,**err))
    save('origin_project_check',rows)
def trial():
    rows=[]
    for p,(K,la) in enumerate([(12,.00005),(12,.001),(12,.01),(12,.1),(12,.36),(12,1.),(12,2.4),(12,8.64),(48,.01),(48,1.)]):
        m=3
        tau=la/K
        bag=[]
        for j in range(12):
            seed=1901100000+1000*p+j
            d=draws(256,K,m,seed)
            t=np.random.default_rng(seed+300).uniform(-.8,.8,256)
            y,a=labels(d,m,t,tau)
            a['all']=pt.generate(d,m,t,tau,mode='all')[1]
            a['reduced']=om.labels(d,m,t,tau)[1]
            bag.append(a)
        pooled={k:np.concatenate([q[k]for q in bag])for k in bag[0]}
        den=np.mean(pooled['all']**2)
        for k,v in pooled.items():
            rows.append(dict(m=m,K=K,la=la,tau=tau,key=k,n=len(v),mean=v.mean(),
                  second=np.mean(v*v),ratio=np.mean(v*v)/den,error=np.mean((v-pooled['reduced'])**2)/den))
        save('origin_project_dev',rows)
        print(K,la,[(k,round(float(np.mean(pooled[k]**2)/den),4))for k in (
           'joint','origin','frozen','sensor','naive','reduced')],flush=True)
if __name__=='__main__':pointwise();trial()
