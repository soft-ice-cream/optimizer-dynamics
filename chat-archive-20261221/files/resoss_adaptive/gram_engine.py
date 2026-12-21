"""Standalone forward, heat and tangent simulation for fair budgets.

No path history or hidden-state smoothing is allocated for any method.
"""
from common import *
from period_core import njit,draws,quadrature,S
from period_bounded import derivatives
from posterior_gate import AMP
from math import pi,cos,sin,sqrt,exp

@njit
def _run(q,p,F,gam,det,nu,sig,xi,clk,err,m,theta,tau,Q,tangent,thermal):
    n,K=xi.shape[:2]
    y=np.empty((n,K,2),np.complex128)
    dy=np.empty((n if tangent else 0,K,2),np.complex128)
    heat=np.zeros((n if thermal else 0,2))
    h=tau/(S*K)
    root=sqrt(h)
    a=np.empty(2);b=np.empty(2);w=np.empty(2)
    x=np.empty(2);v=np.empty(2);dx=np.empty(2);dv=np.empty(2)
    for i in range(n):
        for l in range(2):
            a[l]=exp(-2.*gam[i,l]*h)
            b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
            w[l]=2*pi*(1 if l==0 else m)/S+h*det[i,l]
            x[l]=q[i,l];v[l]=p[i,l]
            dx[l]=0.;dv[l]=0.
        for k in range(K):
            for l in range(2):
                y[i,k,l]=0j
                if tangent:dy[i,k,l]=0j
            for f in range(S):
                force=derivatives(x[0],x[1],m)
                step=h*(.5 if k==0 and f==0 else 1.)
                # Both mode tangents must reference the same pre-kick state.
                r0=dx[0];r1=dx[1]
                for l in range(2):
                    coef=complex(Q[l,0,f],Q[l,1,f])
                    y[i,k,l]+=coef*x[l]
                    e=xi[i,k,l,f]
                    pm=a[l]*(v[l]-step*theta[i]*force[l])+b[l]*e
                    if thermal:
                        d=-a[l]*step*force[l]/b[l]
                        heat[i,0]+=d*e
                        heat[i,1]+=d*d
                    angle=w[l]+root*nu[i,l]*clk[i,k,l,f]
                    c=cos(angle);s=sin(angle)
                    x[l],v[l]=c*x[l]+s*pm,c*pm-s*x[l]
                    if tangent:
                        dy[i,k,l]+=coef*dx[l]
                        g=force[l]+theta[i]*(force[l+2]*r0+force[l+3]*r1)
                        du=a[l]*(dv[l]-step*g)
                        dx[l],dv[l]=c*dx[l]+s*du,c*du-s*dx[l]
            for l in range(2):
                y[i,k,l]+=sig[i,l]*complex(err[i,k,l,0],err[i,k,l,1])
    return y,dy,heat

def simulate_one(d,m,t,tau,tangent=True,thermal=False):
    return _run(*d,m,t*AMP,tau,quadrature(m),tangent,thermal)
def sample(n,K,m,seed,kind='mix'):
    return draws(n,K,m,seed,clock=kind),np.random.default_rng(seed+5000).uniform(-1.,1.,n)
def check():
    from readrisk_core import actual,feature
    from period_bounded import simulate
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,1.),(12,8.64),(48,.0003),(48,8.64),(192,1.),(512,1.)):
            tau=la/K
            d,t=sample(33,K,m,3200000000+m*200000+K*100+int(la*10))
            y,dy,_,h=actual(d,m,t*AMP,tau)
            yes,D,G=simulate_one(d,m,t,tau,True,True)
            no=simulate_one(d,m,t,tau,False,False)[0]
            ref=simulate(d,m,t*AMP,tau)[0]
            errs=[np.max(abs(x-z))for x,z in [(y,yes),(dy,D),(h,G),(no,yes),(ref,yes)]]
            assert max(errs)<2.e-10,errs
            rows.append(dict(K=K,la=la,m=m,sim=errs[0],deriv=errs[1],heat=errs[2],path=errs[3],old=errs[4]))
    print(len(rows),max(max(x[k]for k in ('sim','deriv','heat','path','old'))for x in rows))
    save('gram_engine_check',rows)
if __name__=='__main__':check()
