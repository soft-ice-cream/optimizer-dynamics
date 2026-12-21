"""Interior equivalence, boundary derivatives, and responses of deliberately saturated records."""
from period_bounded import *
import period_flow_fast as prior
from period_flow_dev import probe
def check_jets():
    rows=[]
    def potential(q,r,m):return sat(q)[0]**m*sat(r)[0]
    for q,r in ((-.75,.3),(3.9,4.8),(-5.2,4.35),(4.,-4.),(4.27,1.7),(-4.4,6.4)):
        for m in (1,2,3):
            a=np.array([potential(q,r,m),*derivatives(q,r,m)])
            h=2.e-4
            err=[]
            for j,ids in enumerate(([1,3,4,6,7,8],[2,4,5,7,8,9])):
                z=np.zeros(6)
                for i,b in [(-2,1),(-1,-8),(1,8),(2,-1)]:
                    x=q+i*h*(1-j);y=r+i*h*j
                    z+=b*np.array([potential(x,y,m),*derivatives(x,y,m)[:5]])/(12*h)
                err.append(np.max(abs(z-a[ids])))
            rows.append(dict(m=m,q=q,r=r,error=max(err)))
    save('bounded_jets',rows)
    assert max(t['error']for t in rows)<1.e-6
def compare():
    rows=[]
    for m in range(1,4):
        for K in (1,3,12,48):
            seed=1620100000+1000*m+K
            data=draws(96,K,m,seed)
            t=np.linspace(-.78,.78,len(data[0]))
            y,k,peak=labels(data,m,t)
            z,l=prior.labels(data,m,t)
            keep=peak<4.
            assert keep.sum()>=80
            obs=np.max(abs(y[keep]-z[keep]))
            error=max(np.max(abs(x[keep]-l[a][keep]))for a,x in k.items())
            rows.append(dict(m=m,K=K,seed=seed,count=int(keep.sum()),obs=obs,error=error))
            print(rows[-1],flush=True)
            assert max(obs,error)<1.e-8
    save('bounded_interiors',rows)
def stress():
    result=[]
    for m in (1,2,3):
        bag=[]
        for j in range(40):
            seed=1620200000+10000*m+2*j
            d=draws(256,12,m,seed)
            # The first observed displacement is forced into the smooth tail.
            d[0][:,0]=np.random.default_rng(seed+1).uniform(4.01,5.25,256)
            t=np.resize(np.array([-.18,.18,.6,-.6]),256)
            y,z,peak=labels(d,m,t)
            assert (peak>4.).all()
            step=1.e-5
            hi=simulate(d,m,t+step)[0];lo=simulate(d,m,t-step)[0]
            def features(y):
                x,r=y.transpose(2,0,1)
                b=r[:,-1]*x[:,0].conj()**m
                return np.column_stack([np.ones(len(y)),np.tanh(.35*x[:,-1].real),np.tanh(.35*r[:,-1].imag),
                    np.tanh(.3*abs(r[:,-1])**2),np.tanh(.3**m*b.imag),np.tanh(.3**m*b.real)])
            fd=(features(hi)-features(lo))/(2*step)
            a=features(y)
            bag.append({k:v[:,None]*a-fd for k,v in z.items()})
        for key in bag[0]:
            x=np.concatenate([u[key]for u in bag])
            mu=x.mean(0);se=x.std(0,ddof=1)/np.sqrt(len(x))
            for i,(a,b)in enumerate(zip(mu,se)):
                result.append(dict(m=m,key=key,feature=i,n=len(x),diff=a,se=b,z=a/b))
        print('stress',m,max(abs(v['z'])for v in result if v['m']==m),flush=True)
        save('bounded_stress',result)
    assert max(abs(v['z'])for v in result)<6.
if __name__=='__main__':
    check_jets();compare();stress()
