"""A strong non-averaged baseline. Linearize the kick at every deterministic
microstep in laboratory coordinates and propagate the two moments exactly.
The conditions and noise are identical to the co-rotating surrogate.
"""
from coframe_system import *
from coframe_proxy import outer
@njit
def step_moments(mu,M,L,H,g,b,angle,delta,chi,m,N):
    # Conditional on the pre-step state, the deterministic affine step is
    # followed by a fresh Gaussian kick and a random rotation.
    # L is the exact Jacobian of the kick and H its intercept before rotation.
    y=np.empty(4);v=np.empty((4,4));T=np.empty((4,4))
    for i in range(4):
        a=H[i]
        for j in range(4):a+=L[i,j]*mu[j]
        y[i]=a
        for j in range(4):
            a=0.
            for h in range(4):a+=L[i,h]*M[h,j]
            T[i,j]=a
    for i in range(4):
        for j in range(4):
            q=H[i]*y[j]+H[j]*(y[i]-H[i])
            for k in range(4):q+=T[i,k]*L[j,k]
            if i==j and i%2==1:q+=.5*b[i//2]**2
            v[i,j]=q
    for i in range(2):
        u=complex(y[2*i],y[2*i+1])*angle[i]*chi[1 if i==0 else m]
        mu[2*i]=u.real;mu[2*i+1]=u.imag
        for j in range(i,2):
            a=v[2*i,2*j];r=v[2*i+1,2*j+1];s=v[2*i+1,2*j];c=v[2*i,2*j+1]
            p=1 if i==0 else m;q=1 if j==0 else m
            U=complex(a+r,s-c)*angle[i]*angle[j].conjugate()*chi[abs(p-q)]
            V=complex(a-r,s+c)*angle[i]*angle[j]*chi[p+q]
            N[2*i,2*j]=.5*(U.real+V.real);N[2*i+1,2*j+1]=.5*(U.real-V.real)
            N[2*i+1,2*j]=.5*(U.imag+V.imag);N[2*i,2*j+1]=.5*(V.imag-U.imag)
    for i in range(4):
        for j in range(i,4):M[i,j]=M[j,i]=N[i,j]

@njit
def propagate(x,t,e,c,g,b,h,nu,det,m,unforced):
    n,K=e.shape[:2]
    out=np.empty((n,4));mean=np.empty_like(out);moment=np.empty((n,4,4))
    coef=np.zeros((4,4));bias=np.zeros(4)
    R=np.empty((4,4))
    angle=np.empty(2,np.complex128);chi=np.empty(7)
    for j in range(7):chi[j]=exp(-.5*j*j*nu*nu*h)
    for l in range(2):
        a=2.*pi*(1 if l==0 else m)/S+(det*h if l else 0.)
        angle[l]=complex(cos(a),sin(a))
        coef[2*l,2*l]=1.;coef[2*l+1,2*l+1]=g[l]
    for k in range(n):
        z=x[k].copy();y=x[k].copy()
        mu=mean[k];M=moment[k]
        for i in range(4):
            mu[i]=x[k,i]
            for j in range(4):M[i,j]=mu[i]*x[k,j]
        for p in range(K):
            for s in range(S):
                d=derivatives(sqrt(2.)*z[0],sqrt(2.)*z[2],m)
                for l in range(2):
                    r=2*l+1
                    a=0. if unforced else h*g[l]*t[k,l]
                    coef[r,0]=a*d[2+l];coef[r,2]=a*d[3+l]
                    bias[r]=a*d[l]/sqrt(2.)-coef[r,0]*z[0]-coef[r,2]*z[2]
                step_moments(mu,M,coef,bias,g,b,angle,det,chi,m,R)
                phi=nu*sqrt(h)*c[k,p,s]
                for l in range(2):
                    r=2*l
                    a=phi*(1 if l==0 else m)
                    vl=bias[r+1]+g[l]*y[r+1]-b[l]/sqrt(2.)*e[k,p,l,s]
                    vl+=coef[r+1,0]*y[0]+coef[r+1,2]*y[2]
                    value=angle[l]*complex(cos(a),sin(a))*complex(y[r],vl)
                    out[k,r]=value.real;out[k,r+1]=value.imag
                    step=0. if unforced else h*t[k,l]*d[l]/sqrt(2.)
                    value=angle[l]*complex(z[r],g[l]*(z[r+1]+step))
                    z[r]=value.real;z[r+1]=value.imag
                for j in range(4):y[j]=out[k,j]
    return out,mean,moment

def predict(z,t,e,c,d,unforced=False):
    return propagate(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m,unforced)
def check():
    from coframe_proxy import asreal
    from numpy.polynomial.hermite_e import hermegauss
    rows=[]
    for m in (1,2,3):
        for K in (1,4,12):
            s=3600400000+m*10000+K
            d=Spec(m=m,K=K)
            z,t=conditions(25,s)
            e,c=draws(len(z),d,s+100)
            y,mu,M=predict(z,t,e,c,d)
            null=predict(z,t,e,c,d,True)
            truth=physical(z,t,e,c,d)
            zero=physical(z,0.*t,e,c,d)
            diff=abs(y-stack(truth['end'])).max()
            sec=abs(null[0]-stack(zero['end'])).max()
            assert sec<1.e-10 and (m!=1 or diff<1.e-9)
            # Independent real 4x4 expectation over every angle of a path.
            a,w=hermegauss(24);w/=np.sqrt(2.*np.pi)
            u=d.nu*np.sqrt(d.h)*a
            T=phasor((2.*np.pi/S+u[:,None])*d.freq[None]+np.array([0.,d.h*d.detune]))
            rot=asreal(T[:,:,None]*np.eye(2)[None],np.zeros((len(u),2,2)))
            g,b=d.factors
            r=stack(z[0]);v=r.copy();H=outer(v,v);sample=v.copy()
            for i in range(K*S):
                F=derivatives(r[0]*np.sqrt(2.),r[2]*np.sqrt(2.),m)
                B=np.diag([1.,g[0],1.,g[1]])
                B[1::2,::2]=np.array([[F[2],F[3]],[F[3],F[4]]])*(g*t[0]*d.h)[:,None]
                hmat=np.zeros(4)
                hmat[1::2]=np.array(F[:2])*(g*t[0]*d.h/np.sqrt(2.))-B[1::2,::2]@r[::2]
                pred=B@v+hmat
                raw=B@(H-outer(v,v))@B.T+outer(pred,pred)
                raw[1::2,1::2]+=np.diag(.5*b*b)
                v=w@(rot@pred)
                H=np.einsum('i,ijk->jk',w,rot@raw@rot.transpose(0,2,1))
                r=stack(unstack(B@r+hmat)*phasor(2.*np.pi/S*d.freq+np.array([0.,d.h*d.detune])))
                sm=B@sample+hmat
                sm[1::2]-=b*e[0,i//S,:,i%S]/np.sqrt(2.)
                sample=stack(unstack(sm)*phasor((2.*np.pi/S+d.nu*np.sqrt(d.h)*c[0,i//S,i%S])*d.freq+np.array([0.,d.h*d.detune])))
            row=dict(m=m,K=K,sim=abs(sample-y[0]).max(),mean=abs(v-mu[0]).max(),raw=abs(H-M[0]).max(),
                      hard=diff,unforced=sec,min_eig=np.linalg.eigvalsh(M-outer(mu,mu)).min())
            print(row,flush=True)
            assert max(row[k]for k in ('sim','mean','raw'))<1.e-9 and row['min_eig']>0.
            rows.append(row)
    save('coframe_tangent_check',rows)
if __name__=='__main__':check()
