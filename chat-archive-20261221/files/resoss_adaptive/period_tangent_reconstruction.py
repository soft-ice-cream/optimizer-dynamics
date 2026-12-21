"""Large-K reconstruction diagnostics without training or tangent solves."""
from period_tangent_resonant_check import draws,bd,starts,TAU,leading,np,mask,velocity,drift
import argparse

BASE=1619000000


def reconstruction(y,z0,data,m,theta,K,factor):
    n=len(y)
    eps=TAU/K
    size=max(1,int(np.ceil(factor*eps**(-.5))))
    J=K//size
    length=size*eps
    val=y[:,:J*size].reshape(n,J,size,2).mean(2)
    prev=np.concatenate([z0,val[:,:-2]],axis=1)
    D=(data[2]*data[3])[:,None,:]
    A=1j*prev*data[5][:,None,:]
    R=drift(prev,m,True)
    beta=velocity(prev,R,D,A,mask(data))
    g=(R-A*beta)/D
    slope=(-data[3]-.5*data[5]**2+1j*data[4])[:,None,:]*prev+theta[:,None,None]*R
    return (g.conj()*(np.diff(val,axis=1)-length*slope)).real.sum((1,2))


def run(m,K,index,n=256):
    seed=BASE+200000*m+10000*index
    vals=[]
    remaining=n
    batch=max(1,min(64,24576//K))
    while remaining>0:
        size=min(batch,remaining)
        used=seed+len(vals)
        d=draws(size,K,m,used)
        theta=.8*np.random.default_rng(used+5000).choice([-1.,1.],size=size)
        y,q,u=bd.simulate(d,m,theta)
        x=starts(d[:7]+(u,)+d[8:],m)[:,:-1]
        M,_,_,est,I,_,_=leading(d,y,x,m,theta)
        obs=[reconstruction(y,x[:,:1],d,m,theta,K,f) for f in (1.,.25,.0625)]
        np.testing.assert_allclose(est,obs[0],atol=1.e-10)
        values=np.column_stack([*(a-M for a in obs),M,np.sqrt(I)])
        vals.append(values)
        remaining-=size
    sq=np.concatenate(vals)**2
    rms=np.sqrt(sq.mean(0))
    se=sq.std(0,ddof=1)/(2.*rms*np.sqrt(len(sq)))
    print(m,K,n,"estimator RMS (1,.25,.0625), M, sqrtI",np.round(rms,4),
          "SE",np.round(se,4),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--m",nargs="+",type=int,default=[1,2,3])
    arg.add_argument("--K",nargs="+",type=int,default=[48,192,768,3072,12288])
    arg.add_argument("--n",type=int,default=256)
    a=arg.parse_args()
    if a.n<4 or a.n>3000 or len(a.K)>15 or min(a.K)<12 or max(a.K)>15000:
        raise ValueError("unsupported diagnostic dimensions")
    for m in a.m:
        for j,K in enumerate(a.K):run(m,K,j,a.n)
