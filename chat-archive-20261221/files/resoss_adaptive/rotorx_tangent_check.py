"""Cross-check analytic covariance tangents by direct path perturbations."""
from rotorx_tangent import *
from scipy.integrate import quad
from scipy.special import i0e,i1e,gammaln
def check_radial():
    h=.08;n=12
    def direct(r):
        d=(n+h+1.)*(n+h-r)
        def integrand(t):
            if t==0.:return 0.
            a=.5*t*r/d
            return np.exp((n-1)*np.log(t)-gammaln(n)-t)*.5*np.sqrt(np.pi*t/d)*(i0e(a)+i1e(a))
        return quad(integrand,0.,np.inf,epsabs=1.e-12,epsrel=1.e-12)[0]
    rows=[]
    for r in np.linspace(0.,12.,25):
        v=angular(r)
        w=direct(r)
        rows.append(dict(R=r,analytic=v,quadrature=w,error=abs(v-w)))
    if max(r['error']for r in rows)>1.e-11:raise ArithmeticError(rows[-1])
    write('angular',rows)
def perturb(hist,current,m,gap,kind,c,N=1024,step=1.e-4,h=.08):
    """Central second differences in each independent Gaussian direction."""
    t=H-1+gap
    x=np.r_[hist[:,0],current];y=np.r_[hist[:,1],0.]
    x/=np.linalg.norm(x);y/=np.linalg.norm(y)
    B=basis(t,kind)
    b=B.T
    if c in (-1.,1.):px=b;py=(c*m)*b
    elif c==0.:
        px=np.vstack([b,b*0.]);py=m*np.vstack([b*0.,b])
    else:raise ValueError
    def perturbations(v):
        return np.concatenate([np.zeros((1,H+1)),step*v,-step*v,.5*step*v,-.5*step*v],axis=0)
    dx=perturbations(px)
    dy=perturbations(py)
    om=2.*np.pi*np.arange(N)/N
    ot=om[:,None]*np.r_[I,t]
    sx=(x[None,:]*np.exp(-1j*dx))@np.exp(-1j*ot).T
    sy=(y[None,:]*np.exp(-1j*dy))@np.exp(-1j*m*ot).T
    ell=-(H+1)*np.log(1.-abs(sx)**2/(H+1+h))-H*np.log(1.-abs(sy)**2/(H+h))
    weight=np.exp(ell-ell[0].max())
    e=weight.sum(1);weight/=e[0];e/=e[0]
    value=(weight*sy*angular(abs(sy)**2)*np.exp(1j*(m*ot[:,H]+dy[:,[H]]))).sum(1)
    def correction(a):
        r=a[1:].reshape(4,-1)-a[0]
        return ((4.*(r[2]+r[3])/.25-r[0]-r[1])/(6.*step**2)).sum()
    return value[0],correction(e),correction(value)-value[0]*correction(e)
def check():
    check_radial()
    rng=np.random.default_rng(2300820001)
    rows=[]
    for m in (2,3,4):
        gap=HORIZONS[m-1]
        t=H-1+gap
        a=char(1.2*np.arange(t+1)[:,None]*np.array([1,m]))
        z=a+.8*(rng.normal(size=a.shape)+1j*rng.normal(size=a.shape))
        h=z[:H];f=z[-1,0]
        methods=PRIMARY+('offset',)
        calc=evaluate(h[None],np.array([f]),m,gap,N=1024,limit=1.e6,methods=methods)
        for kind in methods:
            for c in (-1,0,1):
                v,e,g=perturb(h,f,m,gap,kind,c)
                s=calc[kind+'_ex']+m*m*calc[kind+'_ey']+c*m*calc[kind+'_ec']
                f0=combine(calc,kind,m,c)
                diff=abs(g-f0[0]);ev=abs(e-s[0])
                row=dict(m=m,gap=gap,kind=kind,c=c,base=abs(v-calc['base'][0]),
                        analytic=abs(f0[0]),direct=abs(g),error=diff,relative=diff/(1.+abs(g)),
                        score=s[0],score_direct=e,score_error=ev,score_relative=ev/(1.+abs(e)))
                rows.append(row)
    print('radial errors',max(float(x['error'])for x in read('angular')))
    for k in ('base','error','relative','score_error','score_relative'):
        worst=max(rows,key=lambda x:x[k])
        print(k,worst[k],worst['m'],worst['kind'],worst['c'])
    write('tangent_check',rows)
    for row in rows:
        if row['base']>1.e-10 or max(row['relative'],row['score_relative'])>5.e-4:raise ArithmeticError(row)
if __name__=='__main__':check()
