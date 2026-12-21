"""Grid-independent bounds on *population* posterior TV for a learned oscillator.

Two checks: an analytic cell envelope for every fitted orbit model and a
quadrature of the exact conditional trajectory KL bound for general models.
The latter is numerical, not a deterministic enclosure. The former uses
exact fractions for coefficient errors and floating arithmetic for the
remaining monotone operations, not a formal interval arithmetic library.
"""
from common import *
from markov_periodic import S,SIG,STEP,TIME,START,matrices
from markov_response import evalfit,fit,training
from period_core import njit
from fractions import Fraction
from math import comb,log,log1p,sqrt,sin,pi
from scipy.special import roots_legendre,erfc
from functools import lru_cache

def differences(model):
    if model['mode']!='orbit' or model['noise']!='shape':raise ValueError('Orbit model required')
    a,b=model['coef'].reshape(2,-1)
    h=Fraction(1,200)
    if S!=20 or float(h)!=STEP:raise ValueError('Only the public design is supported')
    def polys(x,j):
        r=[]
        for k in range(max(len(x),1+(S-j)//2)):
            i=2*k+j
            ref=(-1)**(i//2)*comb(S,i)*h**i if i<=S else 0
            fitted=Fraction(float(x[k]))/100**k if k<len(x) else 0
            r.append(float(abs(ref-fitted)))
        return np.array(r)
    return polys(a,2),polys(b,1)
@lru_cache(None)
def grid(cells,T,R):
    h=R/cells
    L=np.arange(cells)*h;U=L+h
    i,j=np.triu_indices(cells)
    weight=(h*h*2./np.pi)*np.exp(-.5*(L[i]**2+L[j]**2))*(1.+(i!=j))
    # Prior mass outside the square, bounded by a union bound.
    outside=2.*erfc(R/np.sqrt(2.))
    M=U[j]**2
    omega=U[i]*U[j]
    w=omega**2
    rho=(1.+STEP**2*w)**(S//2)
    # Uniform bound on ||F_micro^k|| for k<=S, and its inverse.
    cond=U[j]/np.maximum(L[i],1.e-15)
    r=np.minimum(cond,1.+TIME*M)
    N=rho*r
    omega_traj=np.minimum(cond,1.+TIME*T*M)
    var=TIME*SIG**2
    maxQ=var*N*N
    # Upper bound on sum E ||x_j||^2. Clip only at the TV stage.
    energy=T*rho**(2*(T-1))*omega_traj**2*((START@START)+(T-1)*maxQ)
    return weight,outside,M,omega,w,N,r,energy
def cell_bound(model,T,cells=128,R=8.):
    if not .5<=R<=10. or not 0<T<=100:raise ValueError
    a,b=differences(model)
    da,db=np.polynomial.polynomial.polyval,np.polynomial.polynomial.polyval
    weight,outside,M,omega,w,N,r,energy=grid(cells,T,R)
    aa=da(w,a);bb=db(w,b)
    beta=TIME*SIG**2
    est=float(model['scale'])**2
    if not est>0.:raise ValueError
    eps=np.sqrt(w*aa**2+bb**2)
    delta=omega*eps
    valid=(omega<=30.)&(bb<.0045)&(delta<.5)
    # For valid cells every segment joining a complex multiplier to its
    # estimate lies in the domain of the same principal fractional power.
    dm=M*eps
    ds=dm/np.maximum(.5,1.-delta)
    # The j=0 additive innovation is always present with full rank.
    low=min(beta,est)*np.maximum(1./S,np.maximum(1./r-ds,0.)**2)
    dq=abs(est-beta)*N*N+est*ds*(2.*N+ds)
    div=.5*(T*(dq/low)**2+energy*dm*dm/low)
    local=np.where(valid,np.minimum(1.,np.sqrt(.5*div)),1.)
    tail=weight[~valid].sum()+outside
    tv=2.*(weight@local+outside)
    return dict(bound=min(1.,tv),tail=tail,interior=weight[valid]@local[valid],mass=weight.sum()+outside)
@njit
def _exact(t,F,Q,T,init):
    z=np.empty((len(t),3))
    for i in range(len(t)):
        a,b,c,d,u,v,w=matrices(t[i,0]**2,t[i,1]**2)
        f=F[i];q=Q[i]
        A=q[0,0];B=q[0,1];C=q[1,1];det=A*C-B*B
        if not min(A,det)>0.:raise ArithmeticError('Covariance')
        # Evaluate tr(R)-logdet(I+R) at eigenvalues of the congruence
        # R = L^{-1}(Q_true-Q_fit)L^{-T}.
        h=u-A;j=v-B;k=w-C
        e=h/A
        g=(j-h*B/A)/sqrt(det)
        r=(k*A-2.*j*B+h*B*B/A)/det
        t0=(e+r)*.5;diff=.5*sqrt((e-r)**2+4.*g*g)
        noise=0.
        for root in (t0+diff,t0-diff):
            if root<-.999999:
                noise=(u*C+w*A-2.*B*v)/det-2.+log(det/(u*w-v*v))
                break
            if abs(root)<1.e-4:
                noise+=root*root*(.5-root*(1./3.-root*(.25-root*.2)))
            else:noise+=root-log1p(root)
        # Accumulated second moments of state, conditional only on theta.
        x=init[0]*init[0];y=init[0]*init[1];s=init[1]*init[1]
        xx=yy=ss=0.
        l=a-f[0,0];m=b-f[0,1];n=c-f[1,0];o=d-f[1,1]
        for j in range(T):
            xx+=x;yy+=y;ss+=s
            x,y,s=(u+a*a*x+2.*a*b*y+b*b*s,
                   v+a*c*x+(a*d+b*c)*y+b*d*s,
                   w+c*c*x+2.*c*d*y+d*d*s)
        X=l*l*xx+2.*l*m*yy+m*m*ss
        Y=l*n*xx+(l*o+m*n)*yy+m*o*ss
        Z=n*n*xx+2.*n*o*yy+o*o*ss
        mean=(C*X-2.*B*Y+A*Z)/det
        if min(noise,mean)<-1.e-10:raise ArithmeticError('Negative KL')
        z[i,0]=.5*max(mean,0.);z[i,1]=.5*T*max(noise,0.)
        z[i,2]=min(1.,sqrt(.5*(z[i,0]+z[i,1])))
    return z
@lru_cache(None)
def nodes(n,R,signed):
    x,w=roots_legendre(n)
    if signed:
        x=x*R;w=w*R
    else:
        x=(x+1.)*R*.5;w=w*R
    f=np.exp(-.5*x*x)*w/np.sqrt(2.*np.pi)
    return np.column_stack([np.repeat(x,n),np.tile(x,n)]),(f[:,None]*f[None]).ravel()
def integrate(b,T,n=96,R=8.,model=evalfit):
    t,w=nodes(n,R,b['mode']=='raw')
    z=_exact(t,*model(t,b),T,START)
    u=w@z
    return dict(mean=u[0],noise=u[1],total=u[0]+u[1],
                pv=min(1.,2.*(u[2]+2.*erfc(R/np.sqrt(2.)))),mass=w.sum())

def validate():
    rng=np.random.default_rng(3500086999)
    t,x,y,z=training(3500086900,1024)
    rows=[]
    for hidden in (True,False):
        for order in range(5):
            b=fit(t,x,y,z if hidden else None,order=order)
            for T in (1,10,100):
                a=cell_bound(b,T)
                u=integrate(b,T)
                v=integrate(b,T,192)
                h=cell_bound(b,T,256)
                row=dict(hidden=int(hidden),order=order,T=T,bound=a['bound'],tail=a['tail'],fine=h['bound'],
                      prior=u['pv'],refine=v['pv'],mass=v['mass'],truncated_mean=v['mean'],truncated_noise=v['noise'])
                print(hidden,order,T,*['%.4g'%row[k]for k in ('bound','fine','prior','refine','tail')],flush=True)
                if v['pv']>h['bound']+1.e-10:raise AssertionError(row)
                rows.append(row)
    save('markov_population_dev',rows)
if __name__=='__main__':validate()
