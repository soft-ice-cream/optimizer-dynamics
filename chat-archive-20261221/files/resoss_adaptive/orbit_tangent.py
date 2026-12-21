"""Strong unaveraged comparison. Linearize every physical kick along a clock bridge.

For a proposed terminal angle phi, the conditional mean clock path advances
by phi/N per step. Thermal forcing is not observed. The covariance of the
clock innovations is projected onto 1-perp *before* addition to the independent
thermal covariance. No neural training, trajectory labels, or Fourier averages.
"""
from orbit_form import *
from period_bounded import derivatives
from coframe_system import cos,sin,sqrt,pi
@njit
def _tangent(initial,t,angles,N,m,g,b,h,nu,detune,bridge):
    n=len(t)
    V=np.zeros((n,len(angles),4,4))
    E=np.zeros((n,len(angles),4))
    G=np.zeros((n,len(angles),4))
    u=np.empty((N,7))
    F=np.empty((4,4))
    v=np.empty(4);w=np.empty(4);w2=np.empty(4)
    for i in range(n):
        f1=h*t[i,0];f2=h*t[i,1]
        for k in range(len(angles)):
            phi=angles[k]
            a=2.*pi/S+phi/N
            c1=cos(a);s1=sin(a)
            c2=cos(m*a+h*detune);s2=sin(m*a+h*detune)
            x,y,r,l=initial[i]
            for j in range(N):
                q=derivatives(sqrt(2.)*x,sqrt(2.)*r,m)
                y=g[0]*(y+f1*q[0]/sqrt(2.))
                l=g[1]*(l+f2*q[1]/sqrt(2.))
                x,y=c1*x-s1*y,s1*x+c1*y
                r,l=c2*r-s2*l,s2*r+c2*l
                u[j,0]=x;u[j,1]=y;u[j,2]=r;u[j,3]=l
                u[j,4]=q[2];u[j,5]=q[3];u[j,6]=q[4]
            # Express the conditional Gaussian in the co-rotating axes.
            F[:,:]=0.
            for a in (0,2):
                p=phi if a==0 else m*phi
                F[a,a]=cos(p);F[a+1,a]= -sin(p)
                F[a,a+1]=sin(p);F[a+1,a+1]=cos(p)
            for a in range(4):
                for v0 in range(4):E[i,k,a]+=F[a,v0]*u[N-1,v0]
            for j in range(N-1,-1,-1):
                x,y,r,l,q11,q12,q22=u[j]
                for a in range(4):
                    P,Q,U,T=F[a]
                    v[a]=nu*sqrt(h)*(-P*y+Q*x+m*(-U*l+T*r))
                    G[i,k,a]+=v[a]
                    # B=F*rotation. Its columns 1 and 3 are thermal directions.
                    P,Q=c1*P+s1*Q,-s1*P+c1*Q
                    U,T=c2*U+s2*T,-s2*U+c2*T
                    w[a]=Q*b[0]/sqrt(2.)
                    w2[a]=T*b[1]/sqrt(2.)
                    Q*=g[0];T*=g[1]
                    F[a,0]=P+Q*f1*q11+T*f2*q12
                    F[a,1]=Q
                    F[a,2]=U+Q*f1*q12+T*f2*q22
                    F[a,3]=T
                for a in range(4):
                    for p in range(a+1):
                        V[i,k,a,p]+=v[a]*v[p]+w[a]*w[p]+w2[a]*w2[p]
            for a in range(4):
                for p in range(a+1):
                    if bridge:V[i,k,a,p]-=G[i,k,a]*G[i,k,p]/N
                    V[i,k,p,a]=V[i,k,a,p]
    return E,V,G
def proxy(z,t,d,angles,bridge=True):
    return _tangent(stack(z),t,angles,S*d.K,d.m,*d.factors,d.h,d.nu,d.detune,bridge)
def gridmix(d,size,radius,pieces):
    # Cubic interpolation of mean and Cholesky factor in the rotated frame.
    # Log diagonals keep a positive-definite covariance at every query.
    s=clock_std(d)*radius
    assert pieces>=4 and s>0.
    angle=np.linspace(-s,s,size+1)
    U=np.linspace(-s,s,pieces+1)
    U=np.r_[U[0]-2.*s/pieces,U,U[-1]+2.*s/pieces]
    p=np.linspace(0.,float(pieces),size+1)
    i=np.minimum(p.astype(np.int64),pieces-1);a=p-i
    c=np.column_stack([-a*(a-1)*(a-2)/6,(a+1)*(a-1)*(a-2)/2,
                             -(a+1)*a*(a-2)/2,(a+1)*a*(a-1)/6])
    rot=stack(phasor(-angle[:,None]*d.freq))
    logs=-.5*(angle/clock_std(d))**2
    logs[[0,-1]]-=np.log(2.)
    logs-=logsumexp(logs)
    return U,i,c,rot,logs
@njit
def _integrate(Y,rot,prior,f,indices,coef):
    p=np.empty(14)
    n,rep=Y.shape[:2]
    M=len(rot)
    ll=np.empty((n,rep))
    a=np.empty((rep,M))
    for i in range(n):
        for j in range(M):
            c0,c1,c2,c3=coef[j];h=indices[j]
            for k in range(14):
                p[k]=c0*f[i,h,k]+c1*f[i,h+1,k]+c2*f[i,h+2,k]+c3*f[i,h+3,k]
            b=prior[j]-p[4]-p[6]-p[9]-p[13]
            p[4]=exp(-p[4]);p[6]=exp(-p[6]);p[9]=exp(-p[9]);p[13]=exp(-p[13])
            x,y,r,l=rot[j]
            for j0 in range(rep):
                u,v,z,w=Y[i,j0]
                a0=(x*u-y*v-p[0])*p[4]
                a1=(x*v+y*u-p[1]-p[5]*a0)*p[6]
                a2=(r*z-l*w-p[2]-p[7]*a0-p[8]*a1)*p[9]
                a3=(r*w+l*z-p[3]-p[10]*a0-p[11]*a1-p[12]*a2)*p[13]
                a[j0,j]=b-.5*(a0*a0+a1*a1+a2*a2+a3*a3)
        for j0 in range(rep):
            top=a[j0].max();v0=0.
            for j in range(M):
                if a[j0,j]>top-60.:v0+=exp(a[j0,j]-top)
            ll[i,j0]=top+log(v0)-2.*log(2.*pi)
    return ll
def fields(E,V):
    B=np.linalg.cholesky(V)
    i,j=np.tril_indices(4)
    f=np.concatenate((E,B[:,:,i,j]),axis=2)
    diag=[4,6,9,13]
    f[:,:,diag]=np.log(f[:,:,diag])
    return f
def score(z,t,d,Y,rad=9.,step=.16,factor=1,size=None,batch=128):
    if size is None:size=mesh(d)*factor
    pieces=int(np.ceil(2.*rad*clock_std(d)/step))
    U,i,c,rot,prior=gridmix(d,size,rad,pieces)
    vals=[]
    for j in range(0,len(z),batch):
        k=slice(j,j+batch)
        E,V,_=proxy(z[k],t[k],d,U)
        vals.append(_integrate(Y[k],rot,prior,fields(E,V),i,c))
    return np.concatenate(vals)
def point_check(k,rep=4):
    # Independent dense finite-difference sensitivity matrix of the actual simulator.
    d=DESIGNS[k];m=d.K*S
    z,t=conditions(rep,3960000000+list(DESIGNS).index(k))
    phi=np.array([-1.3,.17,1.8])
    E,V,G=proxy(z,t,d,phi)
    data=[]
    H=np.eye(3*m)
    for j,ang in enumerate(phi):
        def obs(A):
            n=len(A)
            e=A[:,:2*m].reshape(n,d.K,2,S)
            c=(A[:,2*m:]+ang/(m*d.nu*np.sqrt(d.h))).reshape(n,d.K,S)
            return stack(physical(np.repeat(z,n,axis=0),np.repeat(t,n,axis=0),np.tile(e,(rep,1,1,1)),
                       np.tile(c,(rep,1,1)),d,False)['end']*phasor(-ang*d.freq)).reshape(rep,n,4)
        delta=1.e-5
        y=obs(np.zeros((1,3*m)))[:,0]
        U=(obs(H*delta)-obs(-delta*H))/(2.*delta)
        g=U[:,2*m:].sum(1)
        U[:,2*m:]-=g[:,None]/m
        A=U.transpose(0,2,1)@U
        row=dict(group=k,phi=ang,position=abs(y-E[:,j]).max(),sens=abs(g-G[:,j]).max(),cov=abs(A-V[:,j]).max())
        data.append(row)
        assert row['position']<1.e-11 and row['sens']<3.e-7 and row['cov']<1.e-7
    return data
def verify():
    rows=[];study=[]
    for k in 'ABCD':
        rows.extend(point_check(k))
        d=DESIGNS[k]
        n=256
        s=3960000200+'ABCD'.index(k)*10000
        b=holdout(d,s,n);t=b['t'];z=b['z'];Y=b['end']
        _,a=input_data(z,t,d)
        base=marginal(a,Y,d,{'ref':np.zeros((n,14))})[0]
        t0=time.perf_counter()
        fine=score(z,t,d,Y,11.,.033,2)
        ref=(guarded(fine[...,None],Y)-guarded(base,Y)).squeeze(-1)
        print(k,'fine',time.perf_counter()-t0,'diff',ref.mean())
        for h in (.25,.16,.12,.08):
            t0=time.perf_counter()
            r=score(z,t,d,Y,9.,h)
            diff=abs(r-fine)
            row=dict(group=k,step=h,count=n,max=diff.max(),p99=np.quantile(diff,.99),mean=diff.mean(),
                     sec=time.perf_counter()-t0,delta=ref.mean(),se=ref.std()/np.sqrt(len(ref)))
            study.append(row);print(row,flush=True)
    save('orbit_tangent_check',rows);save('orbit_tangent_step',study)
if __name__=='__main__':verify()
