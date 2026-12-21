"""Static zero-clock impulse columns and fourth thermal moments in one pass.

All quantities are functions of the visible design. This is an independent
implementation of phase_analytic + phase_response + phase_prior with the
third-Hermite clock-skewness integral replaced by a small tensor contraction.
"""
from common import np,save,time
from coframe_system import stack,S,njit,derivatives
from gramaudit_phase_erm import encode,layout,setup
from gramaudit_phase_angle import geometric
from gramaudit_phase_interpret import fisher
from gramaudit_phase_slow import natural,plan
from phaseop import clock_std,mean_factors,columns
from math import sqrt,sin,cos,pi

@njit
def zero(z,theta,g,b,K,h,m,detune):
    N=S*K
    steps=np.empty((N,4,4))
    x=z.copy()
    ramp=np.zeros(4)
    J=np.zeros((4,4))
    J[1,0]=1.
    J[0,1]=-1.
    J[3,2]=m
    J[2,3]=-m
    A=np.empty((4,4))
    H=np.zeros((4,4,4))
    R=np.zeros((4,4))
    Y=np.empty((4,4,4))
    Y1=np.empty((4,4,4))
    M=np.zeros((4,4,4))
    P=np.zeros((4,4))
    V=np.zeros((4,4))
    B=np.zeros(4)
    F=np.zeros(4)
    T=np.zeros((4,4))
    M1=np.empty((4,4,4))
    Z=np.empty((4,4))
    HPH=np.empty((4,4,4))
    C=np.empty((4,4))
    node=np.empty(4)
    E=np.zeros((4,4))
    rot=np.empty((2,2))
    peak=0.
    third=np.zeros((2,4))
    for l in range(2):
        p=2*l
        a=(1 if l==0 else m)*(2.*pi/S)+(h*detune if l else 0.)
        r=cos(a)
        s=sin(a)
        rot[l,0]=r
        rot[l,1]=s
        E[p,l]=b[l]*s/sqrt(2.)
        E[p+1,l]=-b[l]*r/sqrt(2.)
        E[p,2+l]=-b[l]*r/sqrt(2.)
        E[p+1,2+l]=-b[l]*s/sqrt(2.)
        v=.5*b[l]*b[l]
        R[p,p]=v*s*s
        R[p,p+1]=R[p+1,p]=-v*s*r
        R[p+1,p+1]=v*r*r
        if m==3:
            coef=(6. if l==0 else 2.)*h*g[l]*theta[l]
            third[l,p]=-s*coef
            third[l,p+1]=r*coef
    for j in range(N):
        peak=max(peak,sqrt(2.)*abs(x[0]),sqrt(2.)*abs(x[2]))
        if peak>=4.:raise ArithmeticError('Polynomial thermal derivatives require an interior reference')
        f=derivatives(sqrt(2.)*x[0],sqrt(2.)*x[2],m)
        for l in range(2):
            a=h*g[l]*theta[l]
            p=2*l
            c,s=rot[l,0],rot[l,1]
            y=g[l]*x[p+1]+a*f[l]/sqrt(2.)
            node[p]=c*x[p]-s*y
            node[p+1]=s*x[p]+c*y
            for q in range(4):
                u=1. if p==q else 0.
                v=g[l]if q==p+1 else a*f[2+l]if q==0 else a*f[3+l]if q==2 else 0.
                A[p,q]=c*u-s*v
                A[p+1,q]=s*u+c*v
            for t in range(2):
                r=p+t
                val=(-s if t==0 else c)*a/sqrt(2.)
                H[r,0,0]=val*f[5+l]
                H[r,0,2]=H[r,2,0]=val*f[6+l]
                H[r,2,2]=val*f[7+l]
        x[:]=node
        steps[j]=A
        ramp=A@ramp+J@x/N
        AP=A@P
        P1=AP@A.T+R
        B1=A@B
        F1=A@F
        V1=A@V@A.T
        T1=A@T
        for i in range(4):
            Y1[i]=A@M[i]@A.T
            HPH[i]=P@H[i]@P
            M1[i]=2.*AP@H[i]@AP.T
            for a0 in range(4):
                for d in range(4):
                    Y[i,a0,d]=M[i,a0,d]+B[i]*P[a0,d]
        for i in range(4):
            for a0 in range(4):
                for d in range(4):
                    h0=H[i,a0,d]
                    B1[i]+=h0*P[a0,d]
                    F1[i]+=h0*(2.*T[a0,d]+V[a0,d]+B[a0]*B[d])
                    for j0 in range(4):
                        M1[i,a0,d]+=A[i,j0]*Y1[j0,a0,d]
                        T1[i,j0]+=2.*h0*Y[d,a0,j0]
            F1[i]+=third[0,i]*(Y[2,0,0]+2.*Y[0,0,2])+3.*third[1,i]*Y[0,0,0]
            for q in range(4):
                T1[i,q]+=third[0,i]*(P[0,0]*P[2,q]+2.*P[0,2]*P[0,q])+3.*third[1,i]*P[0,0]*P[0,q]
                C[i,q]=0.
                for a0 in range(4):
                    for d in range(4):
                        C[i,q]+=M[i,a0,d]*H[q,a0,d]
                        V1[i,q]+=2.*HPH[i,a0,d]*H[q,a0,d]
        Z=A@C
        V=.5*(V1+V1.T)+Z+Z.T
        P=.5*(P1+P1.T)
        T=T1@A.T
        B=B1
        F=F1
        M[:]=M1
    return x,ramp-J@x,P,B,V,M,F,T,steps,E,peak

@njit
def transfer(W,steps,E,nu,m,h):
    T=W.copy()
    N=len(steps)
    out=np.empty((N,4,4))
    cov=np.zeros((4,4))
    for j in range(N-1,-1,-1):
        Z=T@E
        out[j]=Z
        for l in range(2):
            f=1 if l==0 else m
            q=.5*(1.+np.exp(-2.*nu*nu*h*j*f*f))
            for i in range(4):
                for k in range(4):
                    cov[i,k]+=q*Z[i,l]*Z[k,l]+(1.-q)*Z[i,l+2]*Z[k,l+2]
        T=T@steps[j]
    return out,cov

def skew_direct(meta,mixed):
    b,M,a=geometric(meta)
    H=mixed+mixed.swapaxes(0,1)+mixed.transpose(1,2,0)
    s=1.+b@b
    u=b/s
    Δ=layout(4)[2]
    e=Δ@b
    v=(e-(e@b)[:,None]*u)/s
    L=a+M.T@b
    J=Δ@a+e@M
    G=H@u
    h=G@u
    x=J@h+2.*v@(G@L)
    x-=np.einsum('pij,ij->p',Δ@M,G)
    x-=v@np.einsum('ijk,ij->k',H,M)
    x-=(e@a)*(h@u)+3.*(b@a)*(v@h)
    return np.r_[np.zeros(4),x]

def compact(meta,project=True):
    d=meta['d']
    W=meta['W']
    z=stack(meta['a']['z'])[0]
    t=meta['a']['t'][0]
    x,dr,P,B,V,M,F,T,steps,E,peak=zero(z,t,*d.factors,d.K,d.h,d.m,d.detune)
    W2=lambda y:W@y@W.T
    m=np.einsum('ia,abc->ibc',W,W@M@W.T)
    base=natural(W@(B+F),W2(P+V+T+T.T))
    v,k=mean_factors(d)
    bridge=meta['D']@columns((1j*k*v).reshape(1,d.K,S,d.m).sum(2))[0]
    delta=clock_std(d)*(W@(dr-bridge))
    b=meta['b']
    U=np.linalg.inv(np.eye(4)+np.outer(b,b))
    C=np.outer(delta,b)+np.outer(b,delta)
    tilt=-encode(np.zeros(4),U@C@U)
    skew=skew_direct(meta,m)
    f=fisher(meta)
    corrected=base-np.linalg.solve(f,tilt+skew)
    out=dict(end=x,two=W@B,four=W@F,cov2=W2(P),cov4=W2(V+T+T.T),
             mixed=m,cross=W2(T),var=W2(V),peak=peak,delta=delta,tilt=tilt,skew=skew,
             pd4=base,joint_micro=corrected,steps=steps,initial=E)
    if project:
        coef,cov=transfer(W,steps,E,d.nu,d.m,d.h)
        out.update(coef=coef,cov=cov,full=cov+W2(meta['a']['phasecov'][0]))
    return out

def check():
    from gramaudit_phase_order_trial import prepared
    from gramaudit_phase_prior import corrected,skewness
    records=[]
    for K in (8,32,128):
        for case in ('none','finite'):
            m=prepared(K,case)
            y,_=corrected(m)
            r=compact(m)
            z=m['micro']
            f=lambda a,b:np.max(abs(a-b))
            moments=max(f(r[k],z[k])for k in ('two','four','cov2','cov4','mixed','cross','var'))
            response=max(f(r[k],m['response'][k])for k in ('coef','cov','full'))
            priors=max(f(r[k],y[k])for k in ('pd4','joint_micro'))
            shift=f(r['end'],m['center'])
            skew=max(f(skew_direct(m,u),skewness(m,u))for u in (r['mixed'],m['slow']['mixed']))
            row=dict(K=K,case=case,moments=moments,response=response,priors=priors,shift=shift,skew=skew)
            print(row,flush=True)
            assert max(moments,response,priors,shift,skew)<1.e-10
            records.append(row)
    save('gramaudit_phase_compact_check',records)

if __name__=='__main__':check()
