"""Leading third central moment, in co-rotating real coordinates.

slow() uses the resonant drift of the averaged SDE, with first and second
variational transport. micro() instead uses every original kick. Neither
requires a simulated trajectory or the realized clock at prediction time.
"""
from orbit_delta import *
from coframe_system import drift
from coframe_proxy import asreal
def hessian(x,t,d):
    """One half of the Hessian of the averaged velocity, including saturation."""
    m=d.m
    a,b=x.T
    e,f=unstack(np.eye(4)).T
    p=(m-1)*a.conj()**max(0,m-2)
    r=(m-1)*(m-2)*a.conj()**max(0,m-3)
    v=.5j*m*2.**(-.5*(m+1))
    first=v*t[:,0,None,None]*((r*b)[:,None,None]*np.outer(e.conj(),e.conj())
                +p[:,None,None]*(np.outer(e.conj(),f)+np.outer(f,e.conj())))
    second=v*t[:,1,None,None]*p.conj()[:,None,None]*np.outer(e,e)
    H=np.stack([first.real,first.imag,second.real,second.imag],1)
    idx=np.flatnonzero(np.max(abs(x),1)*sqrt(2.)>4.)
    if len(idx):H[idx]=_bounded_second(x[idx],t[idx],m)
    return H
@njit
def _bounded_second(x,t,m):
    H=np.zeros((len(x),4,4,4))
    p=np.empty(4)
    for j in range(128):
        u=2.*pi*j/128
        p[0]=cos(u);p[1]=-sin(u)
        p[2]=cos(m*u);p[3]=-sin(m*u)
        for i in range(len(x)):
            a,b=x[i]
            D=derivatives(sqrt(2.)*(p[0]*a.real+p[1]*a.imag),sqrt(2.)*(p[2]*b.real+p[3]*b.imag),m)
            for l in range(2):
                v=2*l
                for r in range(4):
                    for q in range(4):
                        s=p[r]*p[q]*D[5+l+r//2+q//2]*t[i,l]/(sqrt(2.)*128.)
                        H[i,v,r,q]-=p[v+1]*s
                        H[i,v+1,r,q]+=p[v]*s
    return H
def velocity(x,t,d):
    y,P,Q=drift(x,t,d)
    return y,asreal(P,Q),hessian(x,t,d)
def step(x,t,d,h):
    u,P,H=velocity(x,t,d)
    v,Q,M=velocity(x+.5*h*u,t,d)
    B=np.eye(4)+.5*h*P
    A=np.eye(4)+h*Q@B
    T=(B.transpose(0,2,1)[:,None]@M)@B[:,None]
    D=h*(T+.5*h*(Q@H.reshape(len(x),4,16)).reshape(T.shape))
    return x+h*v,A,.5*(D+D.transpose(0,1,3,2))
def mixed(T):
    return T+T.transpose(0,2,1,3)+T.transpose(0,2,3,1)
def slow(z,t,d,pieces=1):
    n=len(z);x=z
    P=np.zeros((n,4,4));B=np.zeros((n,4));M=np.zeros((n,4,4,4))
    R=np.diag(np.repeat(.25*S*d.factors[1]**2/pieces,2))
    for j in range(d.K*pieces):
        x,A,H=step(x,t,d,d.tau/(d.K*pieces))
        J=.5*(A+np.eye(4))
        F=A.transpose(0,2,1);G=J.transpose(0,2,1)
        W=P+.25*R
        L=P@F+.5*R@G
        # E[(Q_i-EQ_i) U_j U_k]. Q is the second thermal variation,
        # U is the first one. The fresh kick enters the Hessian at half strength.
        U=A[:,None]@M@F[:,None]
        M=(A@U.reshape(n,4,16)).reshape(M.shape)+2.*L.transpose(0,2,1)[:,None]@H@L[:,None]
        P=A@P@F+J@R@G
        B=mv(A,B)+np.einsum('niab,nab->ni',H,W)
    return stack(x),P,mixed(M),B
@njit
def _third(initial,t,angles,N,m,g,b,h,nu,detune):
    # A full deterministic trajectory per input. Differential propagation for
    # one endpoint-conditioned clock, retaining all unaveraged force terms.
    n=len(t)
    V=np.zeros((n,4,4))
    M=np.zeros((n,4,4,4))
    A=np.empty((N,4,4));F=np.empty((N+1,4,4))
    G=np.empty((N,4));H=np.empty((N,4))
    C=np.empty((4,4));T=np.empty((4,4));J=np.empty(4)
    L=np.empty((N,4));Uc=np.empty(4);R=np.zeros((4,4))
    for i in range(n):
        f1=h*t[i,0];f2=h*t[i,1]
        a1=g[0]*f1;a2=g[1]*f2
        phi=angles[i]
        p=2.*pi/S+phi/N
        c1=cos(p);s1=sin(p)
        c2=cos(m*p+h*detune);s2=sin(m*p+h*detune)
        x,y,r,l=initial[i]
        for j in range(N):
            q=derivatives(sqrt(2.)*x,sqrt(2.)*r,m)
            y=g[0]*(y+f1*q[0]/sqrt(2.));l=g[1]*(l+f2*q[1]/sqrt(2.))
            x,y=c1*x-s1*y,s1*x+c1*y
            r,l=c2*r-s2*l,s2*r+c2*l
            D=A[j]
            D[0,0]=c1-s1*a1*q[2];D[0,1]=-s1*g[0];D[0,2]=-s1*a1*q[3];D[0,3]=0.
            D[1,0]=s1+c1*a1*q[2];D[1,1]= c1*g[0];D[1,2]= c1*a1*q[3];D[1,3]=0.
            D[2,2]=c2-s2*a2*q[4];D[2,3]=-s2*g[1];D[2,0]=-s2*a2*q[3];D[2,1]=0.
            D[3,2]=s2+c2*a2*q[4];D[3,3]= c2*g[1];D[3,0]= c2*a2*q[3];D[3,1]=0.
            G[j,0]=-y;G[j,1]=x;G[j,2]=-m*l;G[j,3]=m*r
            for a in range(4):H[j,a]=q[5+a]
        F[N,:,:]=0.
        for a in (0,2):
            p=phi if a==0 else m*phi
            F[N,a,a]=cos(p);F[N,a+1,a]=-sin(p)
            F[N,a,a+1]=sin(p);F[N,a+1,a+1]=cos(p)
        Uc[:]=0.
        for j in range(N-1,-1,-1):
            for a in range(4):
                t0,t1,t2,t3=F[j+1,a]
                L[j,a]=t0*G[j,0]+t1*G[j,1]+t2*G[j,2]+t3*G[j,3]
                Uc[a]+=L[j,a]
                for p0 in range(4):
                    F[j,a,p0]=t0*A[j,0,p0]+t1*A[j,1,p0]+t2*A[j,2,p0]+t3*A[j,3,p0]
        C[:,:]=0.
        R[0,0]=.5*b[0]**2*s1*s1;R[0,1]=-.5*b[0]**2*s1*c1;R[1,0]=R[0,1];R[1,1]=.5*b[0]**2*c1*c1
        R[2,2]=.5*b[1]**2*s2*s2;R[2,3]=-.5*b[1]**2*s2*c2;R[3,2]=R[2,3];R[3,3]=.5*b[1]**2*c2*c2
        for j in range(N):
            # C is Cov(u_j,u_final) in mixed frames before this kick.
            for a in range(4):
                J[a]=nu**2*h*(L[j,a]-Uc[a]/N)
                for u in range(4):
                    T[u,a]=A[j,u,0]*C[0,a]+A[j,u,1]*C[1,a]+A[j,u,2]*C[2,a]+A[j,u,3]*C[3,a]
                    # Rotation follows the thermal impulse, so its mixed term includes that impulse.
                    T[u,a]+=R[u,0]*F[j+1,a,0]+R[u,1]*F[j+1,a,1]+R[u,2]*F[j+1,a,2]+R[u,3]*F[j+1,a,3]
            for a in range(4):
                for v in range(a+1):
                    r0=C[0,a]*C[0,v]
                    r1=C[0,a]*C[2,v]+C[0,v]*C[2,a]
                    r2=C[2,a]*C[2,v]
                    h1=sqrt(2.)*a1*(H[j,0]*r0+H[j,1]*r1+H[j,2]*r2)
                    h2=sqrt(2.)*a2*(H[j,1]*r0+H[j,2]*r1+H[j,3]*r2)
                    v0=J[a]*J[v]
                    x=-s1*h1-(T[1,a]*J[v]+T[1,v]*J[a])-G[j,1]*v0
                    y= c1*h1+(T[0,a]*J[v]+T[0,v]*J[a])+G[j,0]*v0
                    r=-s2*h2-m*(T[3,a]*J[v]+T[3,v]*J[a]+G[j,3]*v0)
                    l= c2*h2+m*(T[2,a]*J[v]+T[2,v]*J[a]+G[j,2]*v0)
                    for k in range(4):
                        M[i,k,a,v]+=F[j+1,k,0]*x+F[j+1,k,1]*y+F[j+1,k,2]*r+F[j+1,k,3]*l
            for a in range(4):
                for u in range(4):
                    C[u,a]=T[u,a]+G[j,u]*J[a]
        for a in range(4):
            for v in range(4):
                for k in range(4):V[i,a,v]+=F[N,a,k]*C[k,v]
                for k in range(v):M[i,a,k,v]=M[i,a,v,k]
    return V,M
def micro(z,t,d,angle=None,bridge=True):
    if angle is None:angle=np.zeros(len(z))
    v,q=_third(stack(z),t,angle,d.K*S,d.m,*d.factors,d.h,d.nu if bridge else 0.,d.detune)
    return v,mixed(q)
