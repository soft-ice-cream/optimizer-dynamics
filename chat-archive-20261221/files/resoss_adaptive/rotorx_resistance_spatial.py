"""Anisotropic white laws and non-unit resonant frequency ratios."""
from rotorx_resistance import *
from rotorx_pair import gaussian
def matrix(rng,p):
    a=gaussian(rng,(p,p))
    B=a.conj().T@a+np.eye(p)*.4
    return B/np.trace(B).real
def validate(samples=16384):
    rows=[];rng=np.random.default_rng(2316800010)
    for n,m in ((1,2),(1,3),(1,4),(2,3),(3,4)):
        h=2*n+2*m+2
        A=matrix(rng,3);B=matrix(rng,5)
        C=np.linalg.cholesky(A).conj().T;D=np.linalg.cholesky(B).conj().T
        beta=rng.uniform(-1.,1.,samples);c=.032
        v=.04;w=.09
        obs=[]
        for sl in parts(samples,256):
            count=sl.stop-sl.start
            x=gaussian(rng,(count,h,len(A)))@C
            y=gaussian(rng,(count,h,len(B)))@D
            def centered(x,y):return moments(x,y,m,center=(1.,1.),order=n)
            u=centered(x,y)
            phi=rng.normal(size=(count,h));psi=rng.normal(size=(count,h))
            a=beta[sl,None]*n+np.sqrt(v)*phi
            b=beta[sl,None]*m+c/np.sqrt(v)*phi+np.sqrt(w-c*c/v)*psi
            r=char(rng.uniform(-np.pi,np.pi,size=(count,1))+np.cumsum(a,1))
            s=char(rng.uniform(-np.pi,np.pi,size=(count,1))+np.cumsum(b,1))
            f=x+.8*r[...,None]/np.sqrt(len(A))
            g=y+1.3*s[...,None]/np.sqrt(len(B))
            z=centered(f,g)
            obs.append(np.column_stack([u,z]))
        a,b=np.concatenate(obs).T
        target=.8**2*1.3**2*np.exp(-v*m-w*n)*np.expm1(c)
        lower=anisotropic(m,h,A,B,order=n)
        zmean=(b.mean()-target)/b.std(ddof=1)*np.sqrt(samples)
        zvar=(np.mean(a*a)-lower)/(a*a).std(ddof=1)*np.sqrt(samples)
        row=dict(order=n,m=m,H=h,N=samples,signal=target,estimate=b.mean(),z_mean=zmean,
                lower=lower,variance=np.mean(a*a),z_var=zvar)
        rows.append(row)
        print(n,m,zmean,zvar,flush=True)
    write('resistance_spatial',rows)
    if max(max(abs(r['z_mean']),abs(r['z_var']))for r in rows)>5.:raise ArithmeticError('anisotropic reference')
if __name__=='__main__':validate()
