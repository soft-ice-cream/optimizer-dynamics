"""Conditional delta method on the full microstep simulator.

Independently computes leading covariance and the thermal+clock bias of the
mean, given the total angle. Also available as a direct rival of a learned
transition. The proof and error regimes are stated in the companion note.
"""
from orbit_tangent import *
@njit
def _bias(initial,t,angles,N,m,g,b,h,nu,detune):
    n=len(t)
    V=np.zeros((n,len(angles),4,4))
    E=np.zeros((n,len(angles),4))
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
        for b0 in range(len(angles)):
            phi=angles[b0]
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
                    E[i,b0,p0]+=D[p0,h0]*v[h0]
                    bias[i,b0,p0]+=D[p0,h0]*mu[h0]
                    for j in range(4):
                        for h1 in range(4):
                            V[i,b0,p0,j]+=D[p0,h0]*C[h0,h1]*D[j,h1]
    return E,V,bias
def conditional(z,t,d,angle):
    return _bias(stack(z),t,angle,S*d.K,d.m,*d.factors,d.h,d.nu,d.detune)
@njit
def _many(Y,rot,prior,f,idx,coeff,gains):
    n,rep=Y.shape[:2]
    L=len(gains);M=len(rot)
    p=np.empty(18)
    ll=np.empty((n,rep,L))
    v0=np.empty((rep,L,M))
    for i in range(n):
        for j in range(M):
            c0,c1,c2,c3=coeff[j];h=idx[j]
            for k in range(18):
                p[k]=c0*f[i,h,k]+c1*f[i,h+1,k]+c2*f[i,h+2,k]+c3*f[i,h+3,k]
            b=prior[j]-p[4]-p[6]-p[9]-p[13]
            p[4]=exp(-p[4]);p[6]=exp(-p[6]);p[9]=exp(-p[9]);p[13]=exp(-p[13])
            x,y,r,l=rot[j]
            m0=p[14]*p[4]
            m1=(p[15]-p[5]*m0)*p[6]
            m2=(p[16]-p[7]*m0-p[8]*m1)*p[9]
            m3=(p[17]-p[10]*m0-p[11]*m1-p[12]*m2)*p[13]
            size=m0*m0+m1*m1+m2*m2+m3*m3
            for j0 in range(rep):
                u,v,z,w=Y[i,j0]
                a0=(x*u-y*v-p[0])*p[4]
                a1=(x*v+y*u-p[1]-p[5]*a0)*p[6]
                a2=(r*z-l*w-p[2]-p[7]*a0-p[8]*a1)*p[9]
                a3=(r*w+l*z-p[3]-p[10]*a0-p[11]*a1-p[12]*a2)*p[13]
                norm=a0*a0+a1*a1+a2*a2+a3*a3
                dot=a0*m0+a1*m1+a2*m2+a3*m3
                for l0 in range(L):
                    alpha=gains[l0]
                    v0[j0,l0,j]=b-.5*(norm+alpha*(alpha*size-2.*dot))
        for j0 in range(rep):
            for l0 in range(L):
                top=v0[j0,l0].max();total=0.
                for j in range(M):
                    if v0[j0,l0,j]>top-60.:total+=exp(v0[j0,l0,j]-top)
                ll[i,j0,l0]=top+log(total)-2.*log(2.*pi)
    return ll
def densities(z,t,d,Y,rad=9.,step=.055,factor=1,size=None,batch=64,gains=(0.,1.)):
    if size is None:size=mesh(d)*factor
    pieces=int(np.ceil(2.*rad*clock_std(d)/step))
    U,i,c,rot,prior=gridmix(d,size,rad,pieces)
    vals=[]
    for j in range(0,len(z),batch):
        k=slice(j,j+batch)
        E,V,b=conditional(z[k],t[k],d,U)
        vals.append(_many(Y[k],rot,prior,np.concatenate([fields(E,V),b],2),i,c,np.array(gains)))
    return np.concatenate(vals)
def check():
    rows=[];dev=[]
    for ki,k in enumerate('ABCD'):
        d=DESIGNS[k]
        s=3960000200+ki*10000
        m=d.K*S
        z,t=conditions(3,s)
        for phi in (-1.3,.17,1.8):
            angle=np.array([phi])
            ee,vv,_=proxy(z,t,d,angle)
            E,V,U=conditional(z,t,d,angle)
            # Half trace Hessian, finite differencing all thermal columns
            # and all projected standard clock columns (rank N-1).
            H=np.eye(3*m)
            H[2*m:,2*m:]-=1./m
            N=len(H)
            def obs(delta):
                A=delta*H
                e=A[:,:2*m].reshape(N,d.K,2,S)
                c=(A[:,2*m:]+phi/(m*d.nu*np.sqrt(d.h))).reshape(N,d.K,S)
                return stack(physical(np.repeat(z,N,axis=0),np.repeat(t,N,axis=0),np.tile(e,(3,1,1,1)),
                               np.tile(c,(3,1,1)),d,False)['end']*phasor(-phi*d.freq)).reshape(3,N,4)
            u0=obs(0.)
            def est(h):return ((obs(h)-u0)+(obs(-h)-u0)).sum(1)/2./h**2
            bias=(4.*est(.006)-est(.012))/3.
            row=dict(group=k,phi=phi,position=abs(E-ee).max(),cov=abs(V-vv).max(),
                      tr=abs(U[:,0]-bias).max(),norm=abs(U).max())
            assert row['position']<1.e-11 and row['cov']<1.e-9 and row['tr']<2.e-6,row
            rows.append(row)
        n=512
        b=holdout(d,s,n);t=b['t'];z=b['z'];Y=b['end']
        _,a=input_data(z,t,d)
        base=marginal(a,Y,d,{'ref':np.zeros((n,14))})[0]
        tic=time.perf_counter();gains=(0.,.25,.5,1.)
        ll=densities(z,t,d,Y,gains=gains)
        elapsed=time.perf_counter()-tic
        fine=densities(z,t,d,Y,11.,.022,2,gains=gains)
        alt=score(z[:16],t[:16],d,Y[:16],9.,.055)
        err=abs(ll[:16,:,0]-alt).max()
        assert err<1.e-7,err
        for i,f in enumerate(gains):
            diff=(guarded(ll,Y)-guarded(base,Y))[:,:,i].mean(1)
            e=abs(ll-fine)[:,:,i]
            row=dict(group=k,alpha=f,n=n,mean=diff.mean(),se=diff.std()/sqrt(n),repro=err,
                   max=e.max(),avg=e.mean(),p99=np.quantile(e,.99),sec=elapsed)
            dev.append(row);print(row,flush=True)
    save('orbit_delta_check',rows);save('orbit_delta_dev',dev)
if __name__=='__main__':check()
