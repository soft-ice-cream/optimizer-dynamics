"""Integrate the edge risk of a frozen node learner under the exact limit law."""
from common import *
import five_oracle as fo
import five_net as fn
from scipy.special import expit,log_ndtr
N,M=fo.N,fo.M
K=N-2
E=np.eye(2);J=np.array([[0.,-1.],[1.,0.]])
F=fo.A.T@fo.C
Z=fo.A-fo.C@(F.T/M)
W=Z.T@Z
RMIN=fo.P*fo.LO**2;RMAX=fo.P*fo.HI**2
def grid(n,mesh=None,centers=()):
    # Split radial panels again at the two knots of the learner feature map.
    rz,rd,w=fo._moment_rule('full',n)
    size=len(np.unique(rd))
    r=rz[::size];d=rd[:size]
    u,weights=fo._legendre(n)
    left=(r[::n]-u[0]*r[n-1::n]/u[-1])/(1-u[0]/u[-1])
    width=(r[n-1::n]-r[::n])/(u[-1]-u[0])
    wd=w[:size]/(weights[0]*width[0])
    cuts=np.r_[left,left[-1]+width[-1]]
    if mesh is not None:
        cuts=np.unique(np.r_[cuts,np.arange(.61,2.25,mesh)])
    sigma=np.sqrt(np.clip(d/K,RMIN,RMAX)/M)
    knots=np.column_stack([fo.R_IN+5*sigma,fo.R_OUT-5*sigma])
    for center,gap,odds in centers:
        diff=d/(K*M*gap)
        midpoint=center+diff*odds
        steps=np.array([-25.,-12.,-6.,-2.,0.,2.,6.,12.,25.])
        knots=np.column_stack([knots,np.clip(midpoint[:,None]+diff[:,None]*steps,cuts[0],cuts[-1])])
    points=np.sort(np.column_stack([np.broadcast_to(cuts,(len(d),len(cuts))),knots]),axis=1)
    span=np.diff(points,axis=-1)
    z=points[:,:-1,None]+span[:,:,None]*u
    v=span[:,:,None]*weights*wd[:,None,None]
    r=z.ravel();D=np.broadcast_to(d[:,None,None],z.shape).ravel();w=v.ravel()
    g,t,k,density=np.concatenate([np.array(fo._weights(r[j:j+1024],D[j:j+1024],N,density=True))
                                   for j in range(0,len(r),1024)],axis=1)
    truth=(g*r,np.zeros_like(r),t,k*r)
    return r,D,w*density,truth
def moment(f,g,d,w):
    a,j,b,c=f
    e,h,p,q=g
    def avg(x):return .5*(w@x)
    A=avg(a*e+j*h)*E+avg(j*e-a*h)*J
    B=(w@(b*p*d/K))*W+avg(c*q)*(F@F.T)
    U=(avg(a*q)*E+avg(j*q)*J)@F.T
    V=F@(avg(c*e)*E-avg(c*h)*J)
    return float(2*np.sum(A*B+U*V))
def measures(f,geom):
    r,d,w,g=geom
    var=moment(f,f,d,w);cov=moment(f,g,d,w);truth=moment(g,g,d,w)
    return dict(variance=var,cov=cov,info=cov**2/var,uncalibrated=2*cov-var,mse=truth-2*cov+var,
                scale=cov/var,fraction=cov**2/(var*truth),signed=np.sign(cov)*cov**2/var)
def analytic(r,d,kind):
    v=np.zeros_like(r)
    if kind=='proxy':return r,v,(K-2)/d,v
    if kind=='bayes':
        g,t,k=fo._weights(r,d,N)
        return r*g,v,t,k*r
    rho=np.clip(d/K,RMIN,RMAX)
    if kind=='clip':return r,v,1/rho,v
    if kind!='mills':raise KeyError(kind)
    sig=np.sqrt(rho/M)
    def mills(x):return np.exp(-.5*x**2-.5*np.log(2.*np.pi)-log_ndtr(x))
    delta=mills((r-fo.R_IN)/sig)-mills((fo.R_OUT-r)/sig)
    return r+sig*delta,v,1/rho,-delta/np.sqrt(M*rho)
def nets(r,d,model):
    if str(model['task'])!='factor':raise ValueError('This integral only covers radial coefficient networks.')
    rho=np.clip(d/K,RMIN,RMAX)
    sig=np.sqrt(rho/M)
    feature=np.column_stack([r,np.log(rho),np.minimum((r-fo.R_IN)/sig,5.),np.minimum((fo.R_OUT-r)/sig,5.)])
    def run(x):
        h=fn.transform(dict(feature=x),model)
        for j in (0,2,4):
            h=h@model[f'{j}.weight'].T+model[f'{j}.bias']
            if j<4:h=h*expit(h)
        return h
    a,j,b,c=np.concatenate([run(feature[i:i+8192])for i in range(0,len(feature),8192)]).T
    return r+sig*a,sig*j,b/rho,-c/np.sqrt(M*rho)
def extract(y):
    cy,ay,b=fo.stats(y)
    x=cy/M
    amp=np.linalg.norm(x,axis=1)
    # At radius zero the chosen extension has zero carrier terms.
    u=x/np.maximum(amp,1.e-300)[:,None]
    D=np.maximum(b-M*amp**2,1.e-20)
    return amp,D,u,ay-x@F.T
def signed_factor(x,f):
    a,j,b,c=f
    _,_,u,s=x
    return a[:,None]*u+j[:,None]*(u@J.T),b[:,None]*s+c[:,None]*(u@F.T)
def values(y,name,model=None):
    obs=extract(y)
    if name=='net':f=nets(*obs[:2],model)
    else:f=analytic(*obs[:2],name)
    return signed_factor(obs,f)
def getfile(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def verify():
    model=getfile(ROOT/'five_net_coefficient_4.npz')
    yy=fo._draw(1024,1290000000)
    h=fn.extract(yy,.001,mode='compact')
    checks={}
    for name,old in [('net',fn.forward(h,model)),('bayes',fo.factors(yy)),
                     ('mills',fn.plug(h)),('clip',fn.plug(h,False))]:
        a=values(yy,name,model)
        checks[name]=max(abs(x-y).max() for x,y in zip(a,old))
    assert max(checks.values())<1.e-7
    rows=[]
    for n in (8,12,18,24):
        geo=grid(n)
        r,d,w,oracle=geo
        for name in ['oracle','proxy','clip','mills','net']:
            f=oracle if name=='oracle'else nets(r,d,model) if name=='net'else analytic(r,d,name)
            rows.append(dict(n=n,cells=len(w),mass=w.sum(),name=name,**measures(f,geo)))
        print(n,len(w),w.sum(),[round(float(x['info']),5)for x in rows if x['n']==n],flush=True)
    assert abs(rows[-5]['info']-29799.528)<.001
    assert abs(rows[-4]['info']-28391.28217)<.001
    delta=max(abs(a['info']-b['info']) for a,b in zip(rows[-10:-5],rows[-5:]))
    assert delta<.1
    record('five_risk_check',dict(forward=checks,max_change=delta))
    save('five_risk',rows)
if __name__=='__main__':verify()
