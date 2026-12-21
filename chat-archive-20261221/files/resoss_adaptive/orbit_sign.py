"""Independent tests for the sign and population gain of one angular gradient step."""
from orbit_radial import *
from scipy.special import ndtr
def weights(s):
    x,w=roots_hermitenorm(256)
    q=gates(s*x)
    f=q[:,2]-q[:,1]
    return (w@(f*f))/np.sqrt(2.*pi)
def leading(s):
    w=lambda b:.5*(exp(-2.*s*s*(b-1)**2)-exp(-2.*s*s*(b+1)**2))
    return (sqrt(3.)/9.)/np.tan(2.*pi/S)*(2.*w(1)-w(2))/S
def asymptotic():
    rows=[]
    for s in (.25,.5,1.,1.5,2.):
        C=leading(s);I=weights(s)
        for K in (1,2,4,8,16,32,64,128,256,512):
            D,p,v,T=radial(K,s)
            d=p[2]*(v[2]-1.)-p[1]*(v[1]-1.)
            if K==512:assert abs(K*d/C-1.)<.004
            rows.append(dict(s=s,K=K,C=C,J=I,mu=d,scaled=K*d,ratio=K*d/C,
                         n5=2.*I*(1.64485362695147/d)**2,limit=C*C/(4.*I),bound=T*K*K))
    save('orbit_sign_constants',rows)
def cases(K,s,count,seed):
    # Direct simulation of the limiting radial distribution. Per period the first
    # kick has known initial phase. Using one scalar conditional Gaussian is exact.
    rng=np.random.default_rng(seed)
    D,p,v,T=radial(K,s)
    d=p[2]*(v[2]-1.)-p[1]*(v[1]-1.)
    out=[]
    for j in range(0,count,2048):
        n=min(2048,count-j)
        w=rng.normal(size=(n,K*S))
        a=2.*s/np.sqrt(K*S)
        phi=np.cumsum(w,axis=1)*a
        lam=.5*phi[:,-1]
        angle=np.arange(K*S)*(4.*pi/S)
        V=(1.-np.cos(phi-w*a+angle).mean(1))/D
        f=gates(lam);q=f[:,2]-f[:,1]
        x=rng.normal(size=n)*np.sqrt(V)
        out.append(np.column_stack((q*(x*x-1.),q*(V-1.))))
    return d,np.concatenate(out)
def run():
    asymptotic()
    rows=[];groups=[]
    for j,K in enumerate((1,2,4,8,16,32)):
        seed0=3961200000+j*1000
        s=1.;count=131072
        d,z=cases(K,s,count,seed0)
        I=weights(s)
        for a,key in enumerate(('ordinary','thermal_rb')):
            u=z[:,a]
            v=u.var(ddof=1)
            row=dict(s=s,K=K,n=count,seed=seed0,key=key,exact=d,mean=u.mean(),se=u.std(ddof=1)/sqrt(len(u)),
                  std=u.std(ddof=1),variance=v,scaled=v*K*K,relative=v/(d*d),asymptotic=2.*I)
            rows.append(row)
            for n in (32,256,2048,8192):
                b=u.reshape(-1,n).mean(1)
                groups.append(dict(s=s,K=K,n=n,key=key,blocks=len(b),wrong=(b<0.).mean(),
                              clt=ndtr(-d*sqrt(n/v)),mse=np.mean((b-d)**2)))
            print(K,key,*[round(x,7)for x in (d,u.mean(),v,v*K*K,v/(d*d))],flush=True)
    save('orbit_sign_variance',rows);save('orbit_sign_error',groups)
if __name__=='__main__':run()
