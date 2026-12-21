"""Verification of translated scores independent of their likelihood recursions."""
from period_shift import *
import period_global_second as pg
import period_global_check as ref
def matrices(data,m,y,tau):
    # Independent dense covariance including all period observation noise.
    q,p,F,gam,det,nu,sig,_,clock,_=data
    M=len(y)*S
    h=tau/M
    ll=0.
    for l in (0,1):
        g=np.exp(-2*gam[l]*h);b=np.sqrt(F[l]*(1.-g*g))
        interp=quadrature(m)[l]
        x=np.zeros((2,M+1));x[:,0]=[q[l],p[l]]
        aux=np.empty((M,M+1))
        for j,t in enumerate(clock[:,l,:].ravel()):
            angle=2.*np.pi*(m if l else 1)/S+h*det[l]+np.sqrt(h)*nu[l]*t
            c=np.cos(angle);s=np.sin(angle)
            aux[j]=x[0]
            x[1]*=g;x[1,j+1]+=b
            x=np.array([[c,s],[-s,c]])@x
        mat=(interp@aux.reshape(-1,S,M+1)).reshape(-1,M+1)
        err=np.stack([y[:,l].real,y[:,l].imag],axis=-1).ravel()-mat[:,0]
        cov=mat[:,1:]@mat[:,1:].T+sig[l]**2*np.eye(len(err))
        ll-=.5*(np.linalg.slogdet(cov)[1]+err@np.linalg.solve(cov,err))
    return ll
def setup(m,K,seed,clock,tau=.72):
    d=draws(1,K,m,seed,tau=tau,clock=clock)
    # Deliberately use a mild clock to avoid underresolution of the posterior.
    d[5][:]=.55*np.array([1.,m])
    d[6][:]=.145
    y=physical(d,m,tau=tau,theta=0.)[0]
    return d,y,direction(y,d,m,tau),clock_stats(d,direction(y,d,m,tau))
def exact_fd(K,clock,u,tau=.72):
    d,y,v,(a,r)=setup(1,K,u,clock,tau)
    p=global_parts(d,1,y,tau)
    base=pg.from_observations(d,1,y,tau)
    est=combine(base,*p)[0]
    def law(t):
        w=list(d);w[8]=w[8]-t*v
        return t*a[0]-.5*t*t*r[0]+ref.linear_logp(tuple(e[0]for e in w),y[0],t,tau)
    h=5.e-4
    val=np.exp(np.array([law(h*k)for k in range(-2,3)])-law(0.))
    truth=np.array([np.dot(val,[1,-8,0,8,-1])/(12*h),np.dot(val,[-1,16,-30,16,-1])/(12*h*h)])
    return np.abs(truth-est)
def changes(m,K,clock,seed,N,tau=.72):
    # Condition on one orthogonal clock complement. Integrate over only
    # the translation line at fixed Y, so that no Monte Carlo error remains.
    d,y,v,(a,r)=setup(m,K,seed,clock,tau)
    assert r[0]>1.e-12
    from scipy.special import roots_hermitenorm
    w,q=roots_hermitenorm(N);q/=np.sqrt(2*np.pi)
    d=[np.repeat(t,N,axis=0)for t in d]
    d[8]+=((w-a[0]/np.sqrt(r[0]))/np.sqrt(r[0]))[:,None,None,None]*v
    y=np.repeat(y,N,axis=0)
    base=pg.from_observations(d,m,y,tau)
    parts=global_parts(d,m,y,tau)
    new=combine(base,*parts)
    ll=np.array([matrices(tuple(t[j] for t in d),m,y[j],tau) for j in range(N)])
    rho=q*np.exp(ll-ll.max())
    return rho@(new-base)/rho.sum()
def check():
    rows=[];lin=[]
    for m in (1,2,3):
        for k,clock in enumerate(('independent','shared')):
            for K in (1,3):
                seed=1481000000+10000*m+100*k+K
                err=changes(m,K,clock,seed,96)
                err2=changes(m,K,clock,seed,240)
                err3=changes(m,K,clock,seed,768)
                if m==1:
                    a=exact_fd(K,clock,seed)
                    lin.append(dict(K=K,clock=clock,seed=seed,first=a[0],second=a[1]))
                rows.append(dict(m=m,clock=clock,K=K,seed=seed,gh96=abs(err).max(),gh240=abs(err2).max(),gh768=abs(err3).max()))
                print(rows[-1])
    save('period_shift_gh',rows);save('period_shift_linear',lin)
    print('linear',lin)
    assert max(r['first']for r in lin)<5.e-7 and max(r['second']for r in lin)<2.e-5
    assert max(r['gh768']for r in rows)<1.e-8
    return rows
if __name__=='__main__':check()
