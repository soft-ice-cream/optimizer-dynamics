"""Known-input microstep tangent control conditional on the complete clock."""
from phaseop import *
from coframe_tangent import step_moments
@njit
def _micro(x,t,e,c,g,b,h,nu,det,m):
    n,K=e.shape[:2]
    ys=np.empty((n,4));ms=np.empty((n,4));Cs=np.empty((n,4,4))
    A=np.empty((4,4));P=np.empty((4,4))
    R=np.empty((4,4));G=np.empty((4,4))
    for i in range(n):
        y=x[i].copy();r=x[i].copy()
        V=np.zeros((4,4))
        center=0.
        for k in range(K):
            for j in range(S):
                D=derivatives(sqrt(2.)*r[0],sqrt(2.)*r[2],m)
                v=nu*sqrt(h)*c[i,k,j]
                center+=v
                for l in range(2):
                    a=(1 if l==0 else m)*(2.*pi/S+v)+(h*det if l else 0.)
                    angle=complex(cos(a),sin(a))
                    p=2*l
                    f=h*t[i,l]*g[l]
                    dx=f*D[2+l];dy=f*D[3+l]
                    for q in range(4):
                        w=(g[l]if q==p+1 else 0.)+(dx if q==0 else dy if q==2 else 0.)
                        z=complex(1. if q==p else 0.,w)*angle
                        A[p,q]=z.real;A[p+1,q]=z.imag
                    u=g[l]*r[p+1]+f*D[l]/sqrt(2.)
                    u0=u+g[l]*(y[p+1]-r[p+1])+dx*(y[0]-r[0])+dy*(y[2]-r[2])-b[l]*e[i,k,l,j]/sqrt(2.)
                    mu=complex(r[p],u)*angle
                    yy=complex(y[p],u0)*angle
                    ms[i,p]=mu.real;ms[i,p+1]=mu.imag
                    ys[i,p]=yy.real;ys[i,p+1]=yy.imag
                    q=.5*b[l]**2
                    G[p,p]=q*angle.imag**2;G[p+1,p+1]=q*angle.real**2
                    G[p,p+1]=G[p+1,p]=-q*angle.imag*angle.real
                for p in range(4):
                    r[p]=ms[i,p];y[p]=ys[i,p]
                    for q in range(4):
                        s=0.
                        for u in range(4):s+=A[p,u]*V[u,q]
                        P[p,q]=s
                for p in range(4):
                    for q in range(p,4):
                        s=G[p,q]if p//2==q//2 else 0.
                        for u in range(4):s+=P[p,u]*A[q,u]
                        V[p,q]=V[q,p]=s
        # Undo the final common rotation in both mean and covariance.
        for l in range(2):
            a=-(1 if l==0 else m)*center
            z=complex(cos(a),sin(a))
            p=2*l
            for q in range(4):A[p,q]=A[p+1,q]=0.
            A[p,p]=A[p+1,p+1]=z.real;A[p,p+1]=-z.imag;A[p+1,p]=z.imag
            u=complex(y[p],y[p+1])*z
            w=complex(r[p],r[p+1])*z
            ys[i,p]=u.real;ys[i,p+1]=u.imag;ms[i,p]=w.real;ms[i,p+1]=w.imag
        Cs[i]=A@V@A.T
    return ys,ms,Cs
def corrected(x,s,z,t,e,c,q,d,a):
    y,u,V=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
    center=stack(a['last'])+displacement(a,d,q['phi'][:,-1])+a.get('bias',0.)
    W=a['W']
    p=mv(W,y-center)
    r=mv(W,u-center)
    Q=W@V@W.transpose(0,2,1)
    R=W@a['phasecov']@W.transpose(0,2,1)
    L=correction(x,p)+vector(r,Q+outer(r,r)-np.eye(4))
    return L,L-vector(s,outer(s,s)-R)
def check():
    rows=[]
    for m in (1,2,3):
        for K in (1,3,12):
            s=3640100000+m*100+K
            d=Spec(m=m,K=K)
            z,t=conditions(16,s)
            e,c=draws(len(t),d,s+20)
            u=physical(z,t,e,c,d)
            g,a=setup_curve(z,t,d)
            x,y,h,r=values(a,g,d,u,c)
            def sample(e):return stack(physical(z,t,e,c,d)['end']*phasor(-u['phi'][:,-1,None]*d.freq))
            p,q,V=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,m)
            step=1.e-5
            v=(sample(step*e)-sample(-step*e))/(2.*step)
            err=abs(v-(p-q)).max()
            mean=abs(sample(e*0.)-q).max()
            # Separate impulse columns checked on one path.
            v0=[]
            N=2*K*S
            E=np.eye(N).reshape(N,K,2,S)
            du,mu,_=_micro(stack(z[:1]).repeat(N,0),t[:1].repeat(N,0),E,c[:1].repeat(N,0),
                        *d.factors,d.h,d.nu,d.detune,m)
            cov=abs((du-mu).T@(du-mu)-V[0]).max()
            r1,r2=corrected(x,r,z,t,e,c,u,d,a)
            check=abs(r1-r2-vector(r,outer(r,r)-a['W']@a['phasecov']@a['W'].transpose(0,2,1))).max()
            row=dict(m=m,K=K,derivative=err,mean=mean,cov=cov,reconstruct=check)
            rows.append(row);print(row,flush=True)
            assert max(mean,cov,check)<1.e-8 and err<1.e-6
    save('phaseop_micro_check',rows)
if __name__=='__main__':check()
