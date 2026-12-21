"""Risk of a linear last layer for a shrinking-time posterior.
Use the original bounded oscillator. All training paths use one physical
solve except the explicit two-point antithetic benchmark.
"""
from common import *
from origin import fields,carriers,S,mask,njit,derivatives,pi,sqrt,cos,sin,exp,quadrature,draws
from posterior_gate import AMP
from weak_posterior import supervised
from period_bounded import simulate
from period_store import dump,load

@njit
def evolve(q,p,F,gam,det,nu,sig,xi,clk,err,shared,t,K,m,tau,Q,P,v,div,g):
    n=len(t)
    y=np.zeros((n,K,2),np.complex128)
    dy=np.zeros_like(y)
    L=-div.copy()
    heat=np.zeros((n,2))
    h=tau/(S*K);root=sqrt(h)
    a=np.empty(2);b=np.empty(2);a2=np.empty(2)
    dx=np.empty((2,3));dv=np.empty((2,3));dz=np.empty((2,3),np.complex128)
    w=np.empty((2,2));r=np.empty((2,2))
    x=np.empty(2);u=np.empty(2)
    for i in range(n):
        for l in range(2):
            a[l]=exp(-2.*gam[i,l]*h);b[l]=sqrt(F[i,l]*(1.-a[l]*a[l]))
            a2[l]=root*sqrt(2.*gam[i,l]*F[i,l])
            x[l]=q[i,l];u[l]=p[i,l]
            dx[l,0]=dv[l,0]=0.
            for k in range(2):
                dx[l,k+1]=-sqrt(2.)*v[i,l,k].real
                dv[l,k+1]=sqrt(2.)*v[i,l,k].imag
        for j in range(K):
            dz[:,:]=0j
            for l in range(2):
                z=complex(q[i,l],-p[i,l])/sqrt(2.)
                for k in range(2):
                    w[l,k]=root*nu[i,l]*(z.conjugate()*g[i,j,l,k]).imag
            if shared[i]:
                for k in range(2):
                    w[0,k]+=w[1,k];w[1,k]=w[0,k]
            for f in range(S):
                force=derivatives(x[0],x[1],m)
                step=h*(.5 if j==0 and f==0 else 1.)
                for l in range(2):
                    for k in range(2):
                        r[l,k]=a2[l]*(g[i,j,l,k].conjugate()*P[l,f]).real
                        L[i,k]+=xi[i,j,l,f]*r[l,k]
                        if l==0 or not shared[i]:L[i,k]+=clk[i,j,l,f]*w[l,k]
                    coef=complex(Q[l,0,f],Q[l,1,f])
                    y[i,j,l]+=coef*x[l]
                    for k in range(3):
                        dz[l,k]+=coef*dx[l,k]
                        dv[l,k]=a[l]*(dv[l,k]-step*(force[l]+t[i]*(force[2+l]*dx[0,k]+force[3+l]*dx[1,k])))
                        if k>0:dv[l,k]-=b[l]*r[l,k-1]
                for l in range(2):
                    ran=xi[i,j,l,f]
                    d=-a[l]*step*force[l]/b[l]
                    heat[i,0]+=d*ran;heat[i,1]+=d*d
                    pm=a[l]*(u[l]-step*t[i]*force[l])+b[l]*ran
                    ang=2.*pi*(1 if l==0 else m)/S+h*det[i,l]+root*nu[i,l]*clk[i,j,l,f]
                    c=cos(ang);s=sin(ang)
                    x[l],u[l]=c*x[l]+s*pm,c*pm-s*x[l]
                    for k in range(3):
                        da=-root*nu[i,l]*w[l,k-1] if k else 0.
                        a0=dx[l,k];b0=dv[l,k]
                        dx[l,k]=c*a0+s*b0+da*u[l]
                        dv[l,k]=c*b0-s*a0-da*x[l]
            for l in range(2):
                noise=complex(err[i,j,l,0],err[i,j,l,1])
                y[i,j,l]+=noise*sig[i,l]
                dy[i,j,l]=dz[l,0]
                for k in range(2):L[i,k]+=(noise.conjugate()*dz[l,k+1]).real/sig[i,l]
    return y,dy,L,heat
def actual(d,m,t,tau):
    kws=[fields(d,m,tau,r)for r in ('free','fixed')]
    pack=lambda k:np.stack([r[k] for r in kws],-1)
    K=d[7].shape[1]
    return evolve(*d,mask(d),t,K,m,tau,quadrature(m),carriers(m),pack('v'),pack('div'),pack('g'))
def response(x,m):
    c=1j*2.**(-.5*(m+1))
    return c*np.column_stack([m*x[:,0].conj()**(m-1)*x[:,1],x[:,0]**m])
def context(x,var):
    p=(abs(x)**2-1.15)/.4
    q=(np.log(var)-2.*np.log(.07))*.8
    return np.column_stack([np.ones(len(p)),np.tanh(p),np.tanh(q)])
def feature(y,m,dy=None):
    n,K,_=y.shape
    e=y.mean(1)
    f=np.maximum(1.,abs(e)/1.6)
    x=e/f
    v=np.diff(y,axis=1)
    raw=np.mean(abs(v)**2,axis=1)*.25
    var=np.clip(raw,.018**2,.16**2)
    # Shift invariant, centered, normalized drift score.
    w=(np.arange(K)-.5*(K-1))/K**1.5
    slope=np.einsum('nki,k->ni',y-e[:,None,:],w)
    R=response(x,m)
    g=(slope*R.conj()).real/var
    G=g.sum(1)
    E=context(x,var)
    Z=G[:,None]*E
    if dy is None:return Z
    de=dy.mean(1)
    dx=de/f-x*np.where(f>1.,(e.conj()*de).real/np.maximum(1.e-10,abs(e)**2),0.)
    dv=np.diff(dy,axis=1)
    ds=np.mean((v.conj()*dv).real,axis=1)*.5*(var==raw)
    dsl=np.einsum('nki,k->ni',dy-de[:,None,:],w)
    c=1j*2.**(-.5*(m+1))
    dR=c*m*np.column_stack([(m-1)*x[:,0].conj()**max(0,m-2)*x[:,1]*dx[:,0].conj()+
             x[:,0].conj()**(m-1)*dx[:,1],x[:,0]**(m-1)*dx[:,0]])
    dg=(((dsl*R.conj()+slope*dR.conj()).real-g*ds)/var).sum(1)
    dE=(1.-E*E)*np.column_stack([np.zeros(n),5.*(x.conj()*dx).real,.8*ds/var])
    return Z,dg[:,None]*E+G[:,None]*dE
def pool(n,K,m,la,seed,debug=False):
    from rbtheta import posterior
    tau=la/K;b=la/np.sqrt(K)
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+5000).uniform(-1.,1.,n)
    y,dy,L,heat=actual(d,m,AMP*t,tau)
    Z,dZ=feature(y,m,dy)
    ant=feature(simulate(d,m,-AMP*t,tau)[0],m)
    g=b*Z[:,0]
    q=.5*(1.-t*t)
    u,w=posterior(np.column_stack([heat[:,0]+AMP*t*heat[:,1],-heat[:,1]]),AMP,32)
    rb=(w*u).sum(1)
    a=(d[0]-1j*d[1])/np.sqrt(2.)
    V=(abs(response(a,m)/d[6])**2).sum(1)/12.
    ans=dict(x=Z,c=context(a,d[6]**2),info=V,t=t,pair=ant,path=dZ,rb=rb,
            teacher=supervised(t,L[:,0],g),weak=AMP*q*L[:,0],
            fixed=supervised(t,L[:,1],g),g=AMP*g/3.)
    if debug:return ans,d,y,dy,L,heat
    for v in ans.values():
        if not np.isfinite(v).all():raise ArithmeticError('nonfinite training input')
    return ans

def check():
    import origin
    from weak_posterior import observable
    from ends_data import heat as pathscore
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,.0003),(48,.01),(192,.03),(512,.0003),(12,1.)):
            n=48
            u,d,y,dy,L,h=pool(n,K,m,la,3060000000+100000*m+K+int(la*1000),True)
            tau=la/K;b=la/np.sqrt(K)
            t=u['t']*AMP
            e=2.e-4
            high,low=[simulate(d,m,t+r*e,tau)[0]for r in (1.,-1.)]
            V=[]
            for k,r in enumerate(('free','fixed')):
                a,F=origin.labels(d,m,t,tau,r)
                V.append(max(abs(y-a).max(),abs(F-L[:,k]).max()))
            yref,z,_=simulate(d,m,t,tau)
            H,D=pathscore(d,z,m,t,tau)
            g=observable(y,m,tau,False)
            vz=abs(u['x'][:,0]-g/b).max()
            dz=abs(u['path']-(feature(high,m)-feature(low,m))/(2.*e)).max()
            dt=abs(dy-(high-low)/(2.*e)).max()
            direct=max(abs(H-AMP*u['t']*D-h[:,0]).max(),abs(h[:,1]-D).max())
            print(m,K,la,max(V),vz,dt,dz,direct,flush=True)
            assert max(*V,vz,direct)<1.e-9 and max(dt,dz)<1.e-5
            rows.append(dict(m=m,K=K,la=la,free=V[0],fixed=V[1],logit=vz,tangent=dt,feature=dz,heat=direct))
    save('readrisk_check',rows)
if __name__=='__main__':check()
