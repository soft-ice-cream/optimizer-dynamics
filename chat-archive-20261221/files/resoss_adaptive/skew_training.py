"""Odd tilt of a conditional Gaussian. Exact normalization without a learned constant.

Conditioning on the terminal angle, a first-variation thermal or clock draw is
centrally symmetric. Every corrected linear score here has identifiable zero
mean even in a nonlinear physical model. Training never uses a predicted clock.
"""
from skew_template import *
from orbit_delta import _bias
from phaseop_tangent import _micro
from coframe_proxy import prepare
from phaseop import heat_sample
from scipy.optimize import minimize
@njit
def _first(initial,t,e,c,angles,N,m,g,b,h,nu,detune):
    n=len(t);val=np.empty((n,4));end=np.empty((n,4))
    for i in range(n):
        x,y,r,l=initial[i]
        u=0.;w=0.;s=0.;v=0.
        phi=angles[i]
        p=2.*pi/S+phi/N
        c1=cos(p);s1=sin(p);c2=cos(m*p+h*detune);s2=sin(m*p+h*detune)
        for j in range(N):
            q=derivatives(sqrt(2.)*x,sqrt(2.)*r,m)
            y=g[0]*(y+h*t[i,0]*q[0]/sqrt(2.))
            l=g[1]*(l+h*t[i,1]*q[1]/sqrt(2.))
            w=g[0]*(w+h*t[i,0]*(q[2]*u+q[3]*s))-b[0]*e[i,j//S,0,j%S]/sqrt(2.)
            v=g[1]*(v+h*t[i,1]*(q[3]*u+q[4]*s))-b[1]*e[i,j//S,1,j%S]/sqrt(2.)
            x,y=c1*x-s1*y,s1*x+c1*y
            r,l=c2*r-s2*l,s2*r+c2*l
            a=nu*sqrt(h)*c[i,j//S,j%S]-phi/N
            u,w=c1*u-s1*w-a*y,s1*u+c1*w+a*x
            s,v=c2*s-s2*v-a*m*l,s2*s+c2*v+a*m*r
        val[i,0]=u;val[i,1]=w;val[i,2]=s;val[i,3]=v
        end[i,0]=x;end[i,1]=y;end[i,2]=r;end[i,3]=l
    return val,end
def first(z,t,d,e,c,angle):
    u,y=_first(stack(z),t,e,c,angle,d.K*S,d.m,*d.factors,d.h,d.nu,d.detune)
    return tuple(stack(unstack(a)*phasor(-d.freq*angle[:,None]))for a in (u,y))
@njit
def _matched(initial,t,angles,N,m,g,b,h,nu,detune):
    n=len(t)
    V=np.zeros((n,4,4))
    E=np.zeros((n,4))
    bias=np.zeros_like(E)
    C=np.empty((4,4))
    D=np.empty((4,4));T=np.empty_like(D)
    J=np.empty(4)
    mu=np.empty(4);psi=np.empty(4)
    L=np.empty(4);k=np.empty(4);v=np.empty(4)
    a=nu**2*h*(1.-1./N)
    sq=sqrt(2.)
    for i in range(n):
        f1=h*t[i,0];f2=h*t[i,1]
        a1=g[0]*f1;a2=g[1]*f2
        for b0 in range(1):
            phi=angles[i]
            p=2.*pi/S+phi/N
            c1=cos(p);s1=sin(p)
            c2=cos(m*p+h*detune);s2=sin(m*p+h*detune)
            x,y,r,l=initial[i]
            C[:,:]=0.
            psi[:]=0.
            mu[:]=0.
            for j in range(N):
                q=derivatives(sq*x,sq*r,m)
                y=g[0]*(y+f1*q[0]/sq)
                l=g[1]*(l+f2*q[1]/sq)
                x,y=c1*x-s1*y,s1*x+c1*y
                r,l=c2*r-s2*l,s2*r+c2*l
                # Deterministic Jacobian for p_j fixed.
                D[0,0]=c1-s1*a1*q[2];D[0,1]=-s1*g[0];D[0,2]=-s1*a1*q[3];D[0,3]=0.
                D[1,0]=s1+c1*a1*q[2];D[1,1]= c1*g[0];D[1,2]= c1*a1*q[3];D[1,3]=0.
                D[2,2]=c2-s2*a2*q[4];D[2,3]=-s2*g[1];D[2,0]=-s2*a2*q[3];D[2,1]=0.
                D[3,2]=s2+c2*a2*q[4];D[3,3]= c2*g[1];D[3,0]= c2*a2*q[3];D[3,1]=0.
                J[0]=-y;J[1]=x;J[2]=-m*l;J[3]=m*r
                b1=a1*(q[5]*C[0,0]+2.*q[6]*C[0,2]+q[7]*C[2,2])/sq
                b2=a2*(q[6]*C[0,0]+2.*q[7]*C[0,2]+q[8]*C[2,2])/sq
                w=1./(N-j)
                scale=(N-j-1)*nu**2*h/N
                for p0 in range(4):
                    t0,t1,t2,t3=D[p0]
                    L[p0]=t0*psi[0]+t1*psi[1]+t2*psi[2]+t3*psi[3]
                    k[p0]=-w*L[p0]
                    v[p0]=t0*mu[0]+t1*mu[1]+t2*mu[2]+t3*mu[3]
                    for h0 in range(4):
                        T[p0,h0]=t0*C[0,h0]+t1*C[1,h0]+t2*C[2,h0]+t3*C[3,h0]
                mu[0]=v[0]-s1*b1-k[1]-.5*a*x
                mu[1]=v[1]+c1*b1+k[0]-.5*a*y
                mu[2]=v[2]-s2*b2-m*k[3]-.5*a*m*m*r
                mu[3]=v[3]+c2*b2+m*k[2]-.5*a*m*m*l
                for p0 in range(4):
                    psi[p0]=(1.-w)*L[p0]+scale*J[p0]
                    for h0 in range(p0+1):
                        u=T[p0,0]*D[h0,0]+T[p0,1]*D[h0,1]+T[p0,2]*D[h0,2]+T[p0,3]*D[h0,3]
                        u+=k[p0]*J[h0]+J[p0]*(k[h0]+a*J[h0])
                        C[p0,h0]=u
                        C[h0,p0]=u
                r0=.5*b[0]*b[0];r1=.5*b[1]*b[1]
                C[0,0]+=r0*s1*s1;C[0,1]-=r0*s1*c1;C[1,0]=C[0,1];C[1,1]+=r0*c1*c1
                C[2,2]+=r1*s2*s2;C[2,3]-=r1*s2*c2;C[3,2]=C[2,3];C[3,3]+=r1*c2*c2
            D[:,:]=0.
            v[0]=x;v[1]=y;v[2]=r;v[3]=l
            for a0 in (0,2):
                p=phi if a0==0 else m*phi
                D[a0,a0]=cos(p);D[a0+1,a0]=-sin(p)
                D[a0,a0+1]=sin(p);D[a0+1,a0+1]=cos(p)
            for p0 in range(4):
                for h0 in range(4):
                    E[i,p0]+=D[p0,h0]*v[h0]
                    bias[i,p0]+=D[p0,h0]*mu[h0]
                    for j in range(4):
                        for h1 in range(4):
                            V[i,p0,j]+=D[p0,h0]*C[h0,h1]*D[j,h1]
    return E,V,bias
def one_angle(z,t,d,angle,block=32):
    # Use matched entries only. This pass evaluates one point per design.
    v=[]
    for j in range(0,len(z),block):
        k=slice(j,j+block)
        u=_matched(stack(z[k]),t[k],angle[k],d.K*S,d.m,*d.factors,d.h,d.nu,d.detune)
        v.append(u)
    return tuple(np.concatenate(a) for a in zip(*v))
def contraction(K,P,r):
    u=mv(P,r)
    v=(outer(u,u)-3.*P)
    if K.ndim==4:return np.einsum('na,nabc,nbc->n',u,K,v)/6.
    return np.einsum('na,niabc,nbc->ni',u,K,v)/6.
def templates(z,t,d):
    a=slow(z,t,d)
    h=micro(z,t,d,bridge=False)
    c=micro(z,t,d)
    return np.stack([a[2],h[1],c[1]],1)
def row(z,t,d,s,check=False):
    g=prepare(z,t,d)
    e,c=draws(len(t),d,s)
    y=physical(z,t,e,c,d)
    lam=y['phi'][:,-1]
    w=stack(y['end']*phasor(-lam[:,None]*d.freq))
    approx=heat_sample(g,y)
    u=first(z,t,d,e,c,lam)
    E,V,B=one_angle(z,t,d,lam)
    if abs(E-u[1]).max()>1.e-8:raise ValueError('base mismatch')
    p,q,R=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
    P=np.linalg.inv(V)
    k=templates(z,t,d)
    raw=contraction(k,P,w-E-B)
    gl=contraction(k,P,u[0])
    gt=contraction(k,P,p-q)
    gs=contraction(k,P,approx)
    if check:
        ce=(np.broadcast_to(lam[:,None,None]/(S*d.K*d.nu*np.sqrt(d.h)),c.shape).copy()
            if d.nu else np.zeros_like(c))
        ang=phasor(-lam[:,None]*d.freq)
        fn=lambda a:stack(physical(z,t,e*a,ce+a*(c-ce),d,False)['end']*ang)
        diff=abs(((fn(1.e-5)-fn(-1.e-5))/2.e-5)-u[0]).max()
        v2=first(z,t,d,-e,2.*ce-c,lam)[0]
        assert diff<1.e-7 and abs(u[0]+v2).max()<1.e-9,diff
    return dict(raw=raw,bridge=gl,thermal=gt,slow=gs,peak=y['peak'],dist=inner(w-E-B,mv(P,w-E-B)))
def samples(d,n,s,check=False):
    z,t=conditions(n,s)
    return join([row(z[i:i+1024],t[i:i+1024],d,s+10+i//1024,check and i==0)for i in range(0,n,1024)])
def clipped(a,b=1.):
    return b*np.tanh(a/b)
def pilot(n):
    rows=[]
    for i,k in enumerate('ABCDEFG'):
        d=DESIGNS[k];seed0=3970010000+i*10000
        t0=time.perf_counter()
        q=samples(d,n,seed0,True)
        print(k,time.perf_counter()-t0,np.quantile(q['dist'],[.99,1.]),flush=True)
        for b in (.25,1.,4.,1000.):
            y=clipped(q['raw'],b)
            for a,key in enumerate(('slow','thermal','bridge')):
                for h in ('plain','thermal','bridge','slow'):
                    v=y[:,a]
                    x=v if h=='plain'else v-clipped(q[h][:,a],b)
                    r=dict(group=k,n=n,base=key,noise=h,clip=b,signal=x.mean(),
                           se=x.std(ddof=1)/sqrt(n),fisher=np.mean(v*v),ratio=x.var()/v.var(),
                           beta=x.mean()/np.mean(v*v),absmax=abs(x).max())
                    rows.append(r)
                    if b==1. and h=='thermal':print(key,*[round(r[u],6)for u in ('signal','se','fisher','ratio','beta')],flush=True)
    save('skew_first_pilot',rows)
if __name__=='__main__':pilot(int(sys.argv[1]))
