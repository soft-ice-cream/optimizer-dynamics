"""Two gains from a local resonant process, including the actual 32-point sensor.

Each candidate has a positive quadratic likelihood on normalized t in [-1,1]^2.
Neither hidden states nor known simulation seeds enter the observation interface.
"""
from common import *
from period_core import njit,TAU
from posterior_gate import AMP
from ends_audit_direct import _mass,clock_rule
from ends_geo_spectral import _logint
import ends_geo_model as model
import ends_geo_quadrature as quad
from math import log,sqrt,exp,cos,sin,atan2
from functools import lru_cache

@njit
def factor(C,obs,mean,moves,m,wrap):
    K=len(C)
    # Retain four response columns (z, theta1, theta2, detuning)
    # and the two columns for the initial-radius conditioning.
    L=np.zeros((4,4));A=np.zeros((4,4));old=np.zeros((4,6));B=np.zeros((4,6))
    G=np.zeros((6,6))
    ell=0.
    for t in range(K-1):
        if t:
            for j in range(4):
                for l in range(4):
                    u=C[t,2,j,l]
                    for h in range(l):u-=A[j,h]*L[l,h]
                    A[j,l]=u/L[l,l]
        for j in range(4):
            for l in range(j+1):
                a=C[t,1,j,l]+C[t+1,0,j,l]
                if t:
                    for h in range(4):a-=A[j,h]*A[l,h]
                for h in range(l):a-=L[j,h]*L[l,h]
                if j==l:
                    if not a>0.:raise ArithmeticError('Non-positive local covariance')
                    L[j,l]=sqrt(a);ell+=log(a)
                else:L[j,l]=a/L[l,l]
            for v in range(6):
                if v==0:
                    z=obs[t+1,j]-obs[t,j]
                    if j==3 and wrap:
                        base=m*(obs[t+1,1]-obs[t,1])
                        z=base+atan2(sin(z-base),cos(z-base))
                    b=z-mean[t,1,j]+mean[t,0,j]-mean[t+1,0,j]
                elif v<3:
                    b=moves[t,1,j]-moves[t,0,j]+moves[t+1,0,j]if v==1+j//2 else 0.
                elif v==3:b=moves[t,3,j]-moves[t,2,j]+moves[t+1,2,j]
                else:b=C[0,2,j,2*(v-4)]if t==0 else 0.
                if t:
                    for h in range(4):b-=A[j,h]*old[h,v]
                for h in range(j):b-=L[j,h]*B[h,v]
                B[j,v]=b/L[j,j]
        for j in range(4):
            for l in range(6):
                old[j,l]=B[j,l]
                for k in range(l,6):G[l,k]+=B[j,l]*B[j,k]
    for i in range(6):
        for j in range(i):G[i,j]=G[j,i]
    return G,ell

@njit
def build_noise(C,mean,step,r,mom,drv,state,speed,shared,m,blur):
    for k in range(len(C)):
        for l in range(4):
            c=l//2
            D=state[c,0];gam=state[c,1];sig=state[c,2]
            radius=r[k,c]
            mean[k,0,l]=(gam*drv[k,l,0]+D*drv[k,l,1]+speed*drv[k,l,2]+sig*drv[k,l,3])
            mean[k,1,l]=step*(-gam*radius+.5*D/radius)if l%2==0 else 0.
            sensor=sig if l%2==0 else sig/(radius*radius)
            for j in range(4):
                same=shared or c==j//2
                extra=0.
                if l%2==0 and j%2==0 and same:
                    q0=speed*step*(1. if l==0 else m*m)*radius
                    q1=speed*step*(1. if j==0 else m*m)*r[k,j//2]
                    extra=blur*q0*q1/180.
                if j==l:extra+=sensor
                for u in range(3):
                    a=D*mom[k,u,l,j,0]
                    if same:a+=speed*mom[k,u,l,j,1]
                    C[k,u,l,j]=a+(-extra if u==2 else extra)

@njit
def local_term(G,ld,C,obs,mean,moves,jac,prior,band,cut,span,uniform):
    # Put each unknown initial radius back into the likelihood via its
    # conditional Gaussian mass. Neglect the small cross-radial covariance.
    s=np.empty(3);h=np.empty((3,3))
    for k in range(3):
        s[k]=G[0,k+1]+(jac[k]if k<2 else 0.)
        for l in range(3):h[k,l]=G[k+1,l+1]
    L=prior-.5*(ld+G[0,0])
    centers=np.empty((2,5))
    for c in range(2):
        j=2*c;u=4+c
        var=C[0,0,j,j]-G[u,u]
        if var<=0.:raise ArithmeticError('Degenerate radial conditioning')
        r=obs[0,j]-mean[0,0,j]-G[0,u]
        v=centers[c]
        for k in range(2):
            v[k]=(moves[0,0,j]if k==c else 0.)-G[1+k,u]
        v[2]=moves[0,2,j]-G[3,u]
        sig=sqrt(var);v[3]=r;v[4]=sig
        if band:
            delta=max(.0001*sig,span*(abs(v[0])+abs(v[1])+cut*abs(v[2])))
            l0=_mass(r,sig,True)
            plus=_mass(r-delta,sig,True)
            neg=_mass(r+delta,sig,True)
            L+=l0
            y=.5*(plus-neg)/delta
            a=max(0.,2.*l0-plus-neg)/(delta*delta)
            for k in range(3):
                s[k]+=v[k]*y
                for l in range(3):h[k,l]+=a*v[k]*v[l]
    correlation=(C[0,0,0,2]-G[4,5])/(centers[0,4]*centers[1,4])
    # Integrate one detuning per path. For the uniform option match the
    # log-integral on the projected span. Enforce the variance bound 1/J.
    if uniform and cut>0.:
        d=max(.0001/cut,span*(abs(h[0,2])+abs(h[1,2])))
        l0=_logint(s[2],h[2,2],cut)
        plus=_logint(s[2]+d,h[2,2],cut)
        neg=_logint(s[2]-d,h[2,2],cut)
        v0=min(cut,max(-cut,.5*(plus-neg)/d))
        v1=max(0.,min((plus+neg-2.*l0)/(d*d),1./max(h[2,2],1.e-12),cut*cut))
    else:
        v=cut*cut/3.
        v1=v/(1.+v*h[2,2])
        v0=s[2]*v1
        l0=.5*(s[2]*v0-log(1.+v*h[2,2]))
    L+=l0
    return (L,s[0]-v0*h[0,2],s[1]-v0*h[1,2],max(0.,h[0,0]-v1*h[0,2]**2),
          h[0,1]-v1*h[0,2]*h[1,2],max(0.,h[1,1]-v1*h[1,2]**2),correlation)

@njit
def solve(obs,r,mom,drv,moves,slot,velo,mass,tau,m,band,cut,span,uniform,wrap,blur,jacobian,dephase=0.):
    n,K=obs.shape[:2];M=slot.shape[2];V=len(velo)
    C=np.empty((K,3,4,4));mean=np.empty((K,2,4));jac=np.empty(2);eff=np.empty((K,4,4))
    state=np.empty((2,4))
    z=np.empty((n,2*V*M*M,13))
    for i in range(n):
        for c in range(2):
            q=0.
            for k in range(K):q+=.5*moves[i,k,1,2*c]/r[i,k,c]
            jac[c]=q*jacobian
        j=0
        for k in range(V):
            speed=velo[k]
            for a in range(M):
                for b in range(M):
                    for l in range(4):
                        state[0,l]=slot[i,0,a,l];state[1,l]=slot[i,1,b,l]
                    prior=state[0,3]+state[1,3]+mass[k]-log(2.)
                    for shared in range(2):
                        build_noise(C,mean,tau/K,r[i],mom[i],drv[i],state,speed,shared,m,blur)
                        current=moves[i]
                        if dephase:
                            jac[:]=0.
                            for step in range(K):
                                eta=m*m*state[0,0]/r[i,step,0]**2+state[1,0]/r[i,step,1]**2
                                eta+=2.*(1-shared)*m*m*speed
                                gain=exp(-dephase*eta*tau/(12.*K))
                                for l in range(4):
                                    for z0 in range(4):
                                        eff[step,l,z0]=moves[i,step,l,z0]*(gain if l<2 else 1.)
                                for l in range(2):
                                    jac[l]+=.5*jacobian*eff[step,1,2*l]/r[i,step,l]
                            current=eff
                        G,ld=factor(C,obs[i],mean,current,m,wrap and shared==1)
                        row=local_term(G,ld,C,obs[i],mean,current,jac,prior,band,cut,span,uniform)
                        for t in range(7):z[i,j,t]=row[t]
                        z[i,j,7]=speed;z[i,j,8]=shared
                        for l in range(2):
                            z[i,j,9+l]=state[l,0]
                            z[i,j,11+l]=state[l,2]
                        j+=1
    return z

def potential(y,m,tau=TAU,*,thermal=1,sensor=1,clock=2,amp=AMP,prior=3,within=True,
              response=True,band=True,wrap=True,blur=1.,jacobian=1.,span=.75,cut=1.3,
              uniform=True,radial='smooth',shift=.58,dephase=0.,**kw):
    if not 0.<span<=3. or clock<1 or thermal<1 or sensor<0 or cut<0.:raise ValueError
    p=model.chart(y,m,tau,radial=radial,**kw)
    gg=model.geometry(p,m,tau,within=within,response=response,amp=amp)
    if sensor==0:slot=model.candidates(p,m,thermal,0)
    else:
        slot=quad.candidates(p,m,tau,amp=amp,thermal=thermal,sensor=sensor,prior_order=prior,shift=shift)
    vel,w=clock_rule(clock)
    z=solve(p['obs'],p['r'],*gg,slot,vel,w,tau,m,band,cut,span,uniform,wrap,blur,jacobian,dephase)
    if not np.isfinite(z).all()or abs(z[:,:,6]).max()>1.00001:raise ArithmeticError('Invalid joint terms')
    return z,p
def equation(y,m,tau=TAU,**kw):return potential(y,m,tau,**kw)[0]
def check():
    from ends_geo_block import factor as one
    from period_core import draws
    from duo_physics import labels
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,.36),(12,8.64),(48,1.),(48,8.64)):
            tau=la/K
            seed=3380000000+100000*m+1000*K+int(la*10)
            t=np.random.default_rng(seed+700).uniform(-AMP,AMP,(64,2))
            B=draws(len(t),K,m,seed)
            y=labels(B,m,t,tau,fast=True)[0]
            z,p=potential(y,m,tau)
            u=equation(y*np.array([1.,-1.]),m,tau)
            u[:,:,1:3]*=-1.
            err=np.max(abs(u-z)/(1.+abs(z)))
            ev=np.min(.5*(z[:,:,3]+z[:,:,5]-np.sqrt((z[:,:,3]-z[:,:,5])**2+4.*z[:,:,4]**2)))
            mom,drv,moves=model.geometry(p,m,tau)
            slot=model.candidates(p,m,1,0)
            C=np.empty((K,3,4,4));mean=np.empty((K,2,4))
            e=f=0.
            mat=np.array([[1.,0.,0.,0.,0.],[0.,1.,0.,0.,0.],[0.,1.,0.,0.,0.],
                          [0.,0.,1.,0.,0.],[0.,0.,0.,1.,0.],[0.,0.,0.,0.,1.]])
            for i in range(24):
                build_noise(C,mean,tau/K,p['r'][i],mom[i],drv[i],slot[i,:,0],1.5,i%2,m,1.)
                G,ld=factor(C,p['obs'][i],mean,moves[i],m,False)
                g,L=one(C,p['obs'][i],mean,moves[i],p['r'][i])
                f=max(f,abs(ld-L),np.max(abs(np.triu(mat.T@G@mat)-g)/(1.+abs(g))))
                if i<4:
                    a=np.zeros((K-1,4,K-1,4));x=np.zeros((K-1,4,6))
                    x[:,:,0]=np.diff(p['obs'][i]-mean[:,0],axis=0)-mean[:-1,1]
                    for l in range(2):
                        k=slice(2*l,2*l+2)
                        x[:,k,1+l]=np.diff(moves[i,:,0,k],axis=0)+moves[i,:-1,1,k]
                        x[0,:,4+l]=C[0,2,:,2*l]
                    x[:,:,3]=np.diff(moves[i,:,2],axis=0)+moves[i,:-1,3]
                    for j in range(K-1):
                        a[j,:,j,:]=C[j,1]+C[j+1,0]
                        if j:
                            a[j,:,j-1,:]=C[j,2];a[j-1,:,j,:]=C[j,2].T
                    a=a.reshape((K-1)*4,-1);x=x.reshape(-1,6)
                    v=x.T@np.linalg.solve(a,x)
                    e=max(e,abs(ld-np.linalg.slogdet(a)[1]),np.max(abs(G-v)/(1.+abs(v))))
            rows.append(dict(K=K,m=m,la=la,scalar=f,full=e,parity=err,mineig=ev,correlation=abs(z[:,:,6]).max()))
    print({k:max(x[k]for x in rows)for k in ('scalar','full','parity','correlation')},
          min(x['mineig']for x in rows))
    assert min(x['mineig']for x in rows)>-1.e-8 and max(max(x[k]for k in ('scalar','full','parity'))for x in rows)<1.e-8
    save('gainlocal_check',rows)
if __name__=='__main__':check()
