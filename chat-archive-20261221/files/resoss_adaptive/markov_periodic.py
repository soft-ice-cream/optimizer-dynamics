"""Independent double-precision reconstruction of MarkovSBI PeriodicSDE.

Source checked: mackelab/markovsbi, markovsbi/tasks/linear_sde_task.py, public
main branch. T in this file counts transitions, so there are T+1 state vectors.
The actual simulator has no measurement noise. The separate Kalman target
uses continuous dynamics plus small initial and sensor covariances.
"""
from common import *
from period_core import njit
from math import log,sqrt,exp,sin,cos,pi
S=20
STEP=.005
TIME=S*STEP
SIG=.1
START=np.array([-.5,.5])
P0=1.e-5
MEAS=1.e-4

@njit
def _paths(u,v,X,Z,h,sig):
    n,T,L=Z.shape[:3]
    y=np.empty((n,T+1,2))
    for i in range(n):
        x=X[i,0];r=X[i,1]
        y[i,0,0]=x;y[i,0,1]=r
        f=-h*u[i];g=h*v[i]
        for t in range(T):
            for j in range(L):
                a=x+f*r+sig*sqrt(h)*Z[i,t,j,0]
                r=r+g*x+sig*sqrt(h)*Z[i,t,j,1]
                x=a
            y[i,t+1,0]=x;y[i,t+1,1]=r
    return y

def simulate(theta,x,z):
    if x.shape!=theta.shape or len(z)!=len(theta) or z.ndim!=4 or z.shape[2:]!=(S,2):
        raise ValueError('Expected theta, x [n,2] and innovations [n,T,20,2]')
    u,v=(theta*theta).T
    y=_paths(u,v,x,z,STEP,SIG)
    if not np.isfinite(y).all():raise ArithmeticError('Nonfinite simulation')
    return y

def sample(seed,n,T,proposal=False):
    rng=np.random.default_rng(seed)
    theta=rng.standard_normal((n,2))
    x=rng.standard_normal((n,2)) if proposal else np.tile(START,(n,1))
    z=rng.standard_normal((n,T,S,2))
    return theta,simulate(theta,x,z)

@njit
def rotation(w,continuous=False):
    # For generator G=[0,-u;v,0], G^2=-w I. M=a I+b G.
    # Q=c I+d(G+G.T)+e G G.T, without assuming circular innovations.
    if continuous:
        phase=TIME*sqrt(w)
        sinc=sin(phase)/phase if phase else 1.
        twice=sinc*cos(phase)
        z=phase*phase
        e=((1.-twice)/z if z>1.e-5 else
                2./3.-z*(2./15.-z*(4./315.-z*2./2835.)))
        return cos(phase),TIME*sinc,SIG**2*TIME*.5*(1.+twice),SIG**2*TIME**2*.5*sinc**2,SIG**2*TIME**3*.5*e
    a=1.;b=c=d=e=0.
    for j in range(S):
        c+=a*a;d+=a*b;e+=b*b
        a,b=a-STEP*w*b,b+STEP*a
    q=STEP*SIG**2
    return a,b,c*q,d*q,e*q

@njit
def matrices(u,v,continuous=False):
    p,q,x,y,z=rotation(u*v,continuous)
    return p,-q*u,q*v,p,x+u*u*z,y*(v-u),x+v*v*z

@njit
def statistics(x):
    # Sufficient statistics for any time-homogeneous affine-free transition
    # (M,Q), expressed relative to the identity to reduce cancellation.
    r=np.zeros((4,4))
    for k in range(len(x)-1):
        a=x[k,0];b=x[k,1]
        term=(x[k+1,0]-a,x[k+1,1]-b,a,b)
        for i in range(4):
            for j in range(4):r[i,j]+=term[i]*term[j]
    return r
@njit
def exact_log(r,p):
    a,b,c,d,A,B,C=p
    a-=1.;d-=1.
    det=A*C-B*B
    if det<=0.:raise ArithmeticError('Invalid covariance.')
    rr=r[0,0]-2.*(a*r[0,2]+b*r[0,3])+a*a*r[2,2]+b*b*r[3,3]+2.*a*b*r[2,3]
    uv=r[0,1]-a*r[1,2]-b*r[1,3]-c*r[0,2]-d*r[0,3]+a*c*r[2,2]+b*d*r[3,3]+(b*c+a*d)*r[2,3]
    ss=r[1,1]-2.*(c*r[1,2]+d*r[1,3])+c*c*r[2,2]+d*d*r[3,3]+2.*c*d*r[2,3]
    return -.5*(C*rr+A*ss-2.*B*uv)/det,-log(2.*pi)-.5*log(det)
@njit
def natural(p):
    # Coefficients for the ten unique entries of statistics and T.
    a,b,c,d,A,B,C=p
    det=A*C-B*B
    if det<=0.:raise ArithmeticError('Invalid covariance')
    a-=1.;d-=1.
    return (-.5*C/det,B/det,(C*a-B*c)/det,(C*b-B*d)/det,-.5*A/det,
            (A*c-B*a)/det,(A*d-B*b)/det,-.5*(C*a*a+A*c*c-2.*B*a*c)/det,
            -(C*a*b+A*c*d-B*(a*d+b*c))/det,-.5*(C*b*b+A*d*d-2.*B*b*d)/det,
            -log(2.*pi)-.5*log(det))
def counts(x):
    y=x[...,1:,:]-x[...,:-1,:]
    v=np.concatenate([y,x[...,:-1,:]],axis=-1)
    r=v.swapaxes(-1,-2)@v
    j,k=np.triu_indices(4)
    return np.concatenate([r[...,j,k],np.ones_like(r[...,0,:1])*(x.shape[-2]-1)],axis=-1)
@njit
def kalman(x,p,init=P0,noise=MEAS):
    # Direct innovation likelihood for x_1,...,x_T.
    a,b,c,d,Q,R,S2=p
    m=x[0,0];l=x[0,1];A=init;B=0.;C=init
    ll=-(len(x)-1)*log(2.*pi)
    for k in range(1,len(x)):
        W=Q+a*a*A+b*b*C+2.*a*b*B+noise
        Z=R+a*c*A+b*d*C+(a*d+b*c)*B
        V=S2+c*c*A+d*d*C+2.*c*d*B+noise
        det=W*V-Z*Z
        if not det>0.:raise ArithmeticError('Transition not positive definite')
        u=x[k,0]-(a*m+b*l);v=x[k,1]-(c*m+d*l)
        p1=(V*u-Z*v)/det;p2=(W*v-Z*u)/det
        ll-=.5*(log(det)+u*p1+v*p2)
        # I-K = noise*predicted_innovation_cov^{-1}.
        m=x[k,0]-noise*p1;l=x[k,1]-noise*p2
        A=noise*(1.-noise*V/det);B=noise*noise*Z/det;C=noise*(1.-noise*W/det)
    return ll

@njit
def evalgrid(x,t,which):
    n=len(t);L=np.empty(n);r=statistics(x);T=len(x)-1
    for i in range(n):
        u=t[i,0]*t[i,0];v=t[i,1]*t[i,1]
        # 0 actual, 1 continuous, 2 continuous+reference noise, 3 EM+noise,
        # 4 continuous+initial, 5 continuous+sensor only, 6 direct EM.
        p=matrices(u,v,which in (1,2,4,5))
        if which<2:
            a,b=exact_log(r,p)
            L[i]=a+T*b
        else:L[i]=kalman(x,p,P0 if which in (2,3,4)else 0.,MEAS if which in (2,3,5)else 0.)
    return L
def unpack(p):
    a,b,c,d,Q,R,Z=p
    return np.array([[a,b],[c,d]]),np.array([[Q,R],[R,Z]])
def reference(u,v,continuous):
    from scipy.linalg import expm
    G=np.array([[0.,-u],[v,0.]])
    eye=np.eye(2)
    if continuous:
        M=expm(TIME*np.block([[G,SIG**2*eye],[np.zeros((2,2)),-G.T]]))
        return M[:2,:2],M[:2,2:]@M[:2,:2].T
    F=eye+STEP*G;P=np.zeros((2,2))
    for k in range(S):P=F@P@F.T+STEP*SIG**2*eye
    return np.linalg.matrix_power(F,S),P

def dense(x,F,Q,init=P0,noise=MEAS):
    T=len(x)-1
    powers=np.array([np.linalg.matrix_power(F,j)for j in range(T+1)])
    B=np.zeros((2*T,2*(T+1)))
    for i in range(T):
        for j in range(i+2):B[i*2:i*2+2,j*2:j*2+2]=powers[i+1-j]
    C=np.kron(np.eye(T+1),Q)
    C[:2,:2]=init*np.eye(2)
    V=B@C@B.T+noise*np.eye(2*T)
    e=(x[1:]-powers[1:]@x[0]).ravel()
    return -T*np.log(2.*np.pi)-.5*(np.linalg.slogdet(V)[1]+e@np.linalg.solve(V,e))
def check():
    rows=[]
    for T in (1,10,100):
        t,x=sample(3500000000+T,16,T)
        for k in range(len(t)):
            u,v=t[k]**2
            r=x[k];z=t[k:k+1];y=evalgrid(r,z,0)[0]
            basic=abs(y-evalgrid(r,z,6)[0])
            natural_err=abs(counts(r)@np.array(natural(matrices(u,v)))-y)
            parity=abs(evalgrid(r,-z,0)[0]-y)
            for c in (False,True):
                p=matrices(u,v,c)
                U,V=unpack(p);F,Q=reference(u,v,c)
                pred=kalman(r,p)
                target=dense(r,F,Q)
                rows.append(dict(T=T,k=k,continuous=int(c),state=abs(U-F).max(),cov=abs(V-Q).max(),
                                 log=abs(pred-target),basic=basic,natural=natural_err,parity=parity))
    rng=np.random.default_rng(3500007637)
    t=rng.normal(size=(200,2));z=rng.normal(size=(200,5,20,2));x=rng.normal(size=(200,2))
    y=simulate(t,x,z);e=0.
    A=np.zeros((len(x),2,2));A[:,0,1]=-t[:,0]**2;A[:,1,0]=t[:,1]**2
    for j in range(5):
        for s in range(S):x=x+STEP*(A@x[:,:,None])[:,:,0]+SIG*np.sqrt(STEP)*z[:,j,s]
        e=max(e,np.max(abs(y[:,j+1]-x)))
    errs={k:max(q[k]for q in rows)for k in ('state','cov','log','basic','natural','parity')}
    print(errs,'paths',e)
    assert max(errs.values())<1.e-7 and e<1.e-12
    for v in rows:v['sim']=e
    save('markov_periodic_check',rows)

if __name__=='__main__':check()
