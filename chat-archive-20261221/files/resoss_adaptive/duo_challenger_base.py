"""Transform to prior or analytical posterior coordinates for an independent NPE."""
from common import *
from duo_plan import AMP,read_data
from functools import lru_cache
from scipy.special import logsumexp,log_ndtr,roots_legendre
@lru_cache(None)
def nodes(n):
    t,w=roots_legendre(n)
    return t,w*.5
def coeff(y):
    p=np.clip(y['p'],1.e-12,1.-1.e-12)
    return (AMP*y['s'][:,:,0],AMP*y['s'][:,:,1],
            AMP**2*y['h'][:,:,0,0],AMP**2*y['h'][:,:,0,1],AMP**2*y['h'][:,:,1,1],
            np.log(np.column_stack([1.-p,p])))
def zint(s,h,right=1.):
    """log( .5 integral_{-1}^right exp(s t - h t^2/2) dt ), h>0."""
    std=np.sqrt(h)
    x=-std-s/std
    y=right*std-s/std
    pos=x>0.
    a=np.where(pos,-y,x)
    b=np.where(pos,-x,y)
    l=log_ndtr(b)
    ratio=np.minimum(-1.e-300,log_ndtr(a)-l)
    result=l+np.log(-np.expm1(ratio))+.5*s*s/h+.5*np.log(.5*np.pi/h)
    return np.where(np.asarray(right)<=-1.,-np.inf,result)
def logparts(c,x,upper=None):
    """points x are [B,J]. Integrate out second parameter at fixed x."""
    b,e,h,r,g,l=[z[:,None,:]for z in c]
    u=x[:,:,None]
    prior=l+u*(b-.5*h*u)
    s=e-r*u
    den=logsumexp(prior+zint(s,g),axis=2)
    if upper is None:return den
    top=logsumexp(prior+zint(s,g,upper[:,:,None]),axis=2)
    return den,np.minimum(1.,np.exp(top-den))
def raw(c,x,y):
    b,e,h,r,g,l=c
    u=x[:,None];v=y[:,None]
    a=l+u*(b-.5*h*u)+v*(e-.5*g*v-r*u)
    return np.logaddexp(a[:,0],a[:,1])
def groups(y,n=24):
    r=np.maximum(np.amax(y['h'],axis=(1,2,3)),np.amax(np.abs(y['s']),axis=(1,2)))
    q=n*2**np.ceil(np.log2(np.maximum(1.,4.*np.sqrt(r)/24.))).astype(int)
    for k in np.unique(q):
        yield int(k),np.flatnonzero(q==k)
def pick(y,sel):return {k:v[sel]for k,v in y.items()}
def prepare(y,theta,n=24):
    out=dict(u=np.empty_like(theta),log=np.zeros(len(theta)),Z=np.zeros(len(theta)))
    for order,ii in groups(y,n):
        vals=single(pick(y,ii),theta[ii],order)
        for k,v in vals.items():out[k][ii]=v
    return out
def single(y,theta,n):
    c=coeff(y)
    x,w=nodes(n)
    t,v=(theta/AMP).T
    grid=np.broadcast_to(x,(len(t),n))
    Z=logsumexp(logparts(c,grid)+np.log(w),axis=1)
    span=.5*(1.+t)
    half=-1.+span[:,None]*(1.+x)
    F=span*np.exp(logsumexp(logparts(c,half)+np.log(w),axis=1)-Z)
    a,G=logparts(c,t[:,None],v[:,None])
    Y=np.column_stack([F,G])
    L=raw(c,t,v)-Z
    if not np.isfinite(L).all()or not np.isfinite(Y).all()or min(1.-Y.max(),Y.min())<-1.e-5:
        raise ArithmeticError('Analytical transform failed')
    return dict(u=np.clip(Y,0.,1.),log=L,Z=Z)
def metric(y,theta,order=32):
    """Independent tensor-product integration using Euclidean exponents."""
    x,w=nodes(order)
    c=coeff(y)
    t,v=(theta/AMP).T
    A=np.stack(np.meshgrid(x,x,indexing='ij'),-1).reshape(-1,2)
    wt=np.outer(w,w).ravel()
    def z(a):
        b,e,h,r,g,l=[z[:,:,None]for z in c]
        u=a[...,0][:,None,:];v=a[...,1][:,None,:]
        y=l+u*(b-.5*h*u)+v*(e-.5*g*v-r*u)
        return logsumexp(y+np.log(wt),axis=(1,2))
    grid=np.broadcast_to(A,(len(t),len(A),2))
    norm=z(grid)
    cut=grid.copy()
    cut[:,:,0]=-1.+(.5*(1.+t[:,None]))*(1.+cut[:,:,0])
    F=.5*(1.+t)*np.exp(z(cut)-norm)
    def partial(a):
        b,e,h,r,g,l=[z[:,:,None]for z in c]
        u=t[:,None,None];v=a[:,None,:]
        z=l+u*(b-.5*h*u)+v*(e-.5*g*v-r*u)
        return logsumexp(z+np.log(w),axis=(1,2))
    top=partial(-1.+.5*(1.+v[:,None])*(1.+x))
    bot=partial(np.broadcast_to(x,(len(t),len(x))))
    G=.5*(1.+v)*np.exp(top-bot)
    return dict(log=raw(c,t,v)-norm,u=np.column_stack([F,G]),Z=norm)
def check():
    rows=[]
    for m in (1,2,3):
        d=read_data(m,0,False,True)
        y=d['y'];t=d['theta']
        sel=np.r_[np.arange(128),np.argsort(y['h'].max((1,2,3)))[-128:]]
        v={k:b[sel]for k,b in y.items()};z=t[sel]
        f=dict(u=np.empty_like(z),Z=np.zeros(len(z)),log=np.zeros(len(z)))
        for order,ii in groups(v,30):
            for part in np.array_split(ii,max(1,len(ii)*order*order//200000)):
                r=metric(pick(v,part),z[part],order)
                for key,value in r.items():f[key][part]=value
        a=prepare(v,z)
        k=prepare(v,z,48)
        errors={k:float(abs(f[k]-a[k]).max())for k in ('log','Z','u')}
        errors['ref']=float(abs(k['u']-f['u']).max())
        errors['hmax']=float(y['h'].max())
        assert max(errors[k]for k in ('u','Z','log','ref'))<1.e-6
        print(m,errors,flush=True)
        rows.append(dict(m=m,**errors))
    save('duo_challenger_base',rows)
if __name__=='__main__':check()
