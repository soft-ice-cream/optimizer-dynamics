"""Joint conditionals of the phase increments and free displacements.
The linear coefficients are frozen at a measured pilot trajectory.
No hidden conditions or feedback from graph labels enter the forward equations.
"""
from graphchallenge_bridge import *
from graphchallenge_raw import measurements
@njit
def _joint(f,y,noise,D,V,G,T,eps,sim,drift,v0):
    b,n,H=y.shape
    L=2*H
    out=np.empty((b,n,L))
    ang=np.empty_like(out)
    co=cos(2.*pi/S);si=sin(2.*pi/S)
    w=np.empty((L,18))
    for a0 in range(b):
        for i in range(n):
            d=D[a0,i];v=V[a0,i];g=G[a0,i]
            sigma=sqrt(P*noise[a0,i])
            damp=exp(-2.*g/S)
            b2=(d/g)*(1.-damp*damp);sb=sqrt(b2)
            rate=exp(-.5*drift*v/S)
            aq=rate*co;ap=rate*si*damp;bq=-rate*si;bp=rate*co*damp
            xx=v0;xp=0.;pp=v0;xt=0.;pt=0.;tt=T
            q=0.;p=0.;h=0.
            x0=0.;p0=0.;h0=0.
            if sim:
                x0=eps[a0,i,0]*sqrt(v0)
                p0=eps[a0,i,1]*sqrt(v0)
                h0=eps[a0,i,2]*sqrt(T)
            sn=0.;cs=0.;ri=0.
            for j in range(L):
                t=j//2
                w[j,0]=q+x0;w[j,1]=xx;w[j,2]=xp;w[j,3]=xt
                w[j,4]=h+h0;w[j,5]=pt;w[j,6]=tt
                if j%2==0:
                    ri=sqrt(2.)*f[a0,i,t,0]
                    sn=f[a0,i,t,2];cs=f[a0,i,t,3]
                    err=y[a0,i,t]-q-x0
                    if sim:err-=sigma*eps[a0,i,3+2*L+t]
                    R=xx+sigma*sigma
                    k0=xx/R;k1=xp/R;k2=xt/R
                    w[j,7]=err/R;w[j,8]=k0;w[j,9]=k1;w[j,10]=k2
                    q+=k0*err;p+=k1*err;h+=k2*err
                    pp-=k1*xp;pt-=k1*xt;tt-=k2*xt
                    xp-=k0*xp;xt-=k0*xt;xx-=k0*xx
                else:
                    w[j,7]=0.;w[j,8]=0.;w[j,9]=0.;w[j,10]=0.
                sn,cs=co*sn+si*cs,co*cs-si*sn
                dq=-ri*sn;dp=-ri*cs
                w[j,11]=dq;w[j,12]=dp
                z=0.
                if sim:
                    e=sb*eps[a0,i,3+j]
                    z=sqrt(v/S)*eps[a0,i,3+L+j]
                    u=z+h0/S
                    x0,p0=aq*x0+ap*p0+si*e+dq*u,bq*x0+bp*p0+co*e+dp*u
                w[j,13]=z
                q,p=aq*q+ap*p+dq*h/S,bq*q+bp*p+dp*h/S
                a1=aq*xx+ap*xp+dq*xt/S
                a2=aq*xp+ap*pp+dq*pt/S
                a3=aq*xt+ap*pt+dq*tt/S
                b1=bq*xx+bp*xp+dp*xt/S
                b3=bq*xt+bp*pt+dp*tt/S
                b4=bq*xp+bp*pp+dp*pt/S
                xx=aq*a1+ap*a2+dq*a3/S+b2*si*si+v*dq*dq/S
                xp=bq*a1+bp*a2+dp*a3/S+b2*si*co+v*dq*dp/S
                pp=bq*b1+bp*b4+dp*b3/S+b2*co*co+v*dp*dp/S
                xt=a3;pt=b3
            u=0.;r=0.;e=0.
            for j in range(L-1,-1,-1):
                dot=w[j,11]*u+w[j,12]*r
                z=w[j,13]+v*dot/S
                u,r,e=aq*u+bq*r,ap*u+bp*r,e+dot/S
                u+=w[j,7]-w[j,8]*u-w[j,9]*r-w[j,10]*e
                out[a0,i,j]=w[j,0]+w[j,1]*u+w[j,2]*r+w[j,3]*e
                angle=w[j,4]+w[j,3]*u+w[j,5]*r+w[j,6]*e
                ang[a0,i,j]=z+angle/S
    return out,ang
def joint(y,cal,seed,*,draw_parameters=True,draw_paths=True,blend=.15,drift=0.,v0=1.):
    b,n,K=y.shape[:3]
    gen=np.random.default_rng(seed)
    f,z,noise=measurements(y,blend=blend)
    D,V,G=[v.reshape(b,n)for v in posterior_parameters(y,cal,gen,sample=draw_parameters)]
    shape=(b,n,K*(2*S+P)+3)
    eps=gen.normal(size=shape)if draw_paths else np.zeros((1,1,1))
    q,a=_joint(f,z,noise,D,V,G,cal['dtune'],eps,draw_paths,drift,v0)
    return dict(a=a,sigma=np.sqrt(noise),D=D,V=V,G=G,q=q)
def synthesize_joint(y,A,cal,seed,lam=1.,*,mode='joint',**kwargs):
    d=joint(y,cal,seed,**kwargs)
    q=d['q']if mode=='joint'else source(y,d,mode,seed)
    return apply_force(y,d,q,A,lam)
def validate(seed=1887350000,B=12000):
    """Check marginal conditional statistics against direct Gaussian conditioning."""
    from graphchallenge_bridgecheck import check_draw
    K=5;L=K*S
    gen=np.random.default_rng(seed)
    y=gen.uniform(-.6,1.,size=(1,1,K,P))
    f,z,noise=measurements(y,blend=.15)
    D=.004;V=.08;G=.008;T=.002;v0=1.;drift=.5
    co=cos(2.*pi/S);si=sin(2.*pi/S)
    damp=np.exp(-2.*G/S);rate=np.exp(-.5*drift*V/S)
    b2=(D/G)*(1.-damp*damp)
    F=rate*np.array([[co,si*damp],[-si,co*damp]])
    H=3+2*L
    x=np.eye(2,H)*np.sqrt(v0)
    J=np.empty((2*L,H))
    for j in range(L):
        J[j]=x[0]
        k=j//2
        theta=f[0,0,k,1]+2.*pi*(j+1)/S
        d=-np.sqrt(2.)*f[0,0,k,0]*np.array([np.sin(theta),np.cos(theta)])
        e=np.zeros(H);e[2]=np.sqrt(T)/S;e[3+L+j]=np.sqrt(V/S)
        J[L+j]=e
        x=F@x+np.outer(d,e)
        x[:,3+j]+=np.sqrt(b2)*np.array([si,co])
    B0=J@J.T;R=B0[:,:L:2]
    Q=B0[:L:2,:L:2]+P*noise.item()*np.eye(L//2)
    inv=R@np.linalg.inv(Q)
    mean=inv@z.ravel();cov=B0-inv@R.T
    def trial(n,sim):
        def rep(x):return np.broadcast_to(x,(n,1,*np.shape(x)[2:]))
        eps=gen.normal(size=(n,1,H+L//2))
        a,b=_joint(rep(f),rep(z),rep(noise),rep(D),rep(V),rep(G),T,eps,sim,drift,v0)
        return np.column_stack([a[:,0,:],b[:,0,:]])
    result=check_draw('joint',trial(B,True),mean,cov,trial(1,False)[0])
    save('graphchallenge_jointcheck',[result]);print(result)
if __name__=='__main__':validate()
