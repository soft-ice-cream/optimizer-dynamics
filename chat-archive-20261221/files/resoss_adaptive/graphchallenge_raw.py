"""Alternative classical approximation using independent within-cycle samples.
No nonlinear solver is needed. The phase and radius are frozen at a local
reference, then Gaussian innovation filtering produces the star-potential
quadratic forms for all neighbors at once.
"""
from graphchallenge_mixture import *
from graphchallenge_fast import fastbp
from math import sin,cos,pi,sqrt,log
@njit
def _expand(z,r,dt):
    b,n,k=z.shape
    L=k*P
    f=np.empty((b,n,L,7))
    # Each observation covers two microsteps. The instantaneous phase
    # reference is linearly interpolated between frame centers.
    for u in range(b):
        for i in range(n):
            for t in range(L):
                slow=(t-.5*(P-1))/P
                left=max(0,min(k-2,int(np.floor(slow))))
                x=max(0.,min(1.,slow-left))
                v=(1.-x)*r[u,i,left]+x*r[u,i,left+1]
                phi=np.angle(z[u,i,left])+x*np.angle(z[u,i,left+1]*np.conj(z[u,i,left]))
                if t>0:
                    f[u,i,t-1,5]=f[u,i,t-1,0]-v
                    f[u,i,t-1,6]=(f[u,i,t-1,1]-phi+pi)%(2*pi)-pi
                angle=phi+2*pi*(t%P)/P
                f[u,i,t,0]=v;f[u,i,t,1]=phi
                f[u,i,t,2]=sin(angle);f[u,i,t,3]=cos(angle)
                f[u,i,t,4]=v*cos(angle)
                f[u,i,t,5]=0.;f[u,i,t,6]=0.
    return f
@njit
def _rows(f,y,noise,heat,spin,gamma,trend,nbr,ito,amp,drift,average_force=False,average_noise=False):
    b,n,L=y.shape
    k=n+1
    step=.5/P
    Si=sin(pi/P);Co=cos(pi/P)
    end=np.empty((b,n,n,n))
    norm=np.empty((b,n))
    G=np.zeros((k,k));rvec=np.zeros(k);tvec=np.zeros(k);result=np.zeros(k)
    for u in range(b):
        for i in range(n):
            D=heat[u,i];V=spin[u,i];damp=gamma[u,i]
            G.fill(0.);rvec.fill(0.);tvec.fill(0.)
            # Diffuse angular and radial offsets.
            p=.5;q=0.;w=3.
            total=0.
            for l in range(L):
                radius=f[u,i,l,0];s=f[u,i,l,2];c=f[u,i,l,3]
                a=sqrt(2.)*c;d=-sqrt(2.)*s*radius
                h=a*p+d*q;g=a*q+d*w
                S=a*h+d*g+P*noise[u,i]
                if S<=0.:raise ArithmeticError('Non-positive innovation variance')
                total+=log(S)
                p-=h*h/S;q-=h*g/S;w-=g*g/S
                for j in range(k):
                    v=-a*rvec[j]-d*tvec[j]
                    if j==0:v+=y[u,i,l]-a*radius
                    rvec[j]+=h*v/S
                    tvec[j]+=g*v/S
                    result[j]=v
                    for z in range(j+1):G[j,z]+=result[z]*(v/S)
                if l==L-1:break
                rvec[0]+=f[u,i,l,5]
                tvec[0]+=f[u,i,l,6]
                tvec[1]+=1./P
                s2=s*Co+c*Si;c2=c*Co-s*Si
                # Angular and radial increments linearized at this observation.
                v=s*s+s2*s2;z=c*c+c2*c2;r=c*s+c2*s2
                if average_noise:
                    v=1.;z=1.;r=0.
                p+=2.*step*D*v
                q+=2.*step*D*r/radius
                w+=2.*step*(D*z/(radius*radius)+V)
                rvec[0]+=step*(-2.*damp*radius*v+ito*D*z/radius)
                tvec[0]-=step*2.*r*(damp+ito*D/(radius*radius))
                rvec[0]+=drift/P/radius
                for j in range(n-1):
                    a0=nbr[i,j]
                    if average_force:
                        v1=f[u,a0,l,2];v2=f[u,a0,l,3]
                        mag=step*DT*amp*f[u,a0,l,0]
                        rvec[j+2]+=mag*(s*v2-c*v1)
                        tvec[j+2]+=mag*(c*v2+s*v1)/radius
                        continue
                    x=f[u,a0,l,4]
                    xp=x*Co-Si*f[u,a0,l,0]*f[u,a0,l,2]
                    rvec[j+2]+=step*DT*amp*(s*x+s2*xp)
                    tvec[j+2]+=step*DT*amp*(c*x+c2*xp)/radius
            for j in range(k):
                for z in range(j):G[z,j]=G[j,z]
            scale=trend/(1.+trend*G[1,1])
            total+=log(1.+trend*G[1,1])
            for j in range(n):
                a=j+(1 if j>0 else 0)
                for z in range(n):
                    d0=z+(1 if z>0 else 0)
                    end[u,i,j,z]=G[a,d0]-scale*G[a,1]*G[1,d0]
            norm[u,i]=total
    return end,norm
def measurements(y,*,blend=.0,high=.0):
    g=observations_geom(y)
    r=g['radius'];z=g['z']
    if blend:
        def sm(x):
            return (1.-2.*blend)*x+blend*(np.concatenate([x[...,:1],x[...,:-1]],-1)
                                        +np.concatenate([x[...,1:],x[...,-1:]],-1))
        r=sm(r);z=sm(z)
    noise=np.maximum(.00032,g['noise']-high*np.mean(r*r,-1))
    return _expand(z,r,DT),y.reshape(*y.shape[:2],-1),noise
def row(z,cal,D,V,*,damp=.5,amp=1.,ito=1.,offset=0.,average_force=False,average_noise=False):
    b,n=z[2].shape
    nbr,rev,bits=pairs(n)
    heat=np.broadcast_to(D,(b,n))
    spin=np.broadcast_to(V,(b,n))
    drift=cal['gamma']*(1.+damp*(heat/cal['heat']-1.))
    G,det=_rows(*z,heat,spin,drift,cal['dtune'],nbr,ito,amp,offset,average_force,average_noise)
    return G,det
def direct(z,cal,D,V,**opts):
    b,n=z[2].shape
    G,det=row(z,cal,D,V,**opts)
    bits=np.column_stack([np.ones(1<<(n-1)),pairs(n)[2]])
    return -.5*(det[...,None]+np.einsum('bnki,ki->bnk',bits@G,bits))
def raw(y,cal,*,blend=0.,high=0.,**cfg):
    z=measurements(y,blend=blend,high=high)
    n=y.shape[1]
    E=direct(z,cal,cal['heat'],cal['spin'],**cfg)
    return fastbp(E,n)
def run():
    rows=[]
    for i in (3,1,2,0):
        tr,y,lab=observations(i,start=1881100000,ntr=768,ntest=768)
        cal=calibration(tr)
        for key,options in [('nominal',None),('empirical',None),('raw',{}),('raw0',dict(ito=0.)),
                    ('rawsoft',dict(blend=.15)),('nohigh',dict(high=.0004)),('gain',dict(amp=.94)),
                    ('nospin',dict(amp=.90,ito=0.,blend=.2))]:
            t=time.perf_counter()
            if key=='nominal':s=apply(y,lambda x:simple(x,cal,False),batch=112)
            elif key=='empirical':s=apply(y,lambda x:predict(x,cal,atten=.94),batch=112)
            else:s=apply(y,lambda x:raw(x,cal,**options),batch=112)
            stats=metric(lab,s)
            print(i,key,round(time.perf_counter()-t,3),round(stats['loss'],5),round(stats['auc'],5),flush=True)
            rows.append(dict(i=i,key=key,**stats))
        save('graphchallenge_raw_dev',rows)
if __name__=='__main__':run()
