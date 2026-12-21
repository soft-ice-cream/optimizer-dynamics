"""Checks of the physical skew tensors by directional derivatives of full paths."""
from skew_template import *
def physical_path(z,t,d,phi,E):
    n=len(E);m=d.K*S
    e=E[:,:2*m].reshape(n,d.K,2,S)
    w=E[:,2*m:]
    clk=w-w.mean(1,keepdims=True)
    if d.nu>0.:clk+=phi/(m*d.nu*sqrt(d.h))
    u=physical(np.tile(z,(n,1)),np.tile(t,(n,1)),e,clk.reshape(n,d.K,S),d,False)
    return stack(u['end']*phasor(-phi*d.freq))
def reduced_path(z,t,d,E):
    # x_{j+1}=flow(x_j+eta_j/2)+eta_j/2
    n=len(E);x=np.tile(z,(n,1))
    h=d.tau/d.K
    for u in (E.reshape(n,d.K,4)*np.repeat(sqrt(S)*d.factors[1]/2.,2)).transpose(1,0,2):
        y=x+.5*unstack(u)
        t0=np.tile(t,(n,1))
        w=y+.5*h*drift(y,t0,d)[0]
        x=x+h*drift(w,t0,d)[0]+unstack(u)
    return stack(x)
def check(fn,D,V,K,v):
    grad=(fn(np.eye(D)*1.e-5)-fn(-np.eye(D)*1.e-5))/2.e-5
    cov=abs(grad.T@grad-V).max()
    U=v@grad.T
    w=fn(U*0.)
    # Scale up directions with low amplitude for the finite difference.
    a=np.maximum(np.sqrt(inner(U,U)),1.e-3)
    U/=a[:,None]
    def curv(r):return inner(v,(fn(U*r)-w)+(fn(-U*r)-w))*a*a/(r*r)
    y=4.*curv(.007)-curv(.014)
    x=np.einsum('ni,nj,nk,ijk->n',v,v,v,K)
    return cov,abs(x-y).max(),abs(x).max(),abs(K-K.transpose(1,0,2)).max()
def run():
    rows=[]
    for j,k in enumerate('ABCDEH'):
        d=DESIGNS[k]
        z,t=conditions(4,3970000000+j)
        v=np.random.default_rng(3970000200+j).normal(size=(12,4))
        v/=np.sqrt(inner(v,v))[:,None]
        ang=np.array([-1.,.2,.75,.36])if d.nu else np.zeros(len(z))
        for name in ('slow','thermal','bridge'):
            if name=='slow':
                E,V,K,B=slow(z,t,d)
            else:
                u=ang if name=='bridge'else ang*0.
                d0=d if name=='bridge'else replace(d,nu=0.)
                V,K=micro(z,t,d,u,name=='bridge')
                E,V0,_=conditional(z,t,d0,u)
                assert max(abs(V[i]-V0[i,i]).max()for i in range(len(z)))<1.e-9
            for i in range(len(t)):
                if name=='slow':
                    fn=lambda x:reduced_path(z[i],t[i],d,x)
                    n=4*d.K
                else:
                    fn=lambda x:physical_path(z[i],t[i],d0,u[i],x)
                    n=d.K*S*3
                cov,err,absolute,sym=check(fn,n,V[i],K[i],v)
                row=dict(group=k,index=i,method=name,cov=cov,third=err,value=absolute,sym=sym)
                rows.append(row)
                assert cov<1.e-8 and err<1.e-8 and sym<1.e-10,row
        z*=3.15
        dx=unstack(np.random.default_rng(3970000400+j).normal(size=(len(z),4)))
        H=hessian(z,t,d)
        h=1.e-5
        Dy=.25*(velocity(z+h*dx,t,d)[1]-velocity(z-h*dx,t,d)[1])/h
        err=abs(Dy-np.einsum('naij,nj->nai',H,stack(dx))).max()
        assert err<1.e-6,err
        print(k,'all',max(r['third'] for r in rows),'saturation',err,flush=True)
    save('skew_template_check',rows)
if __name__=='__main__':run()
