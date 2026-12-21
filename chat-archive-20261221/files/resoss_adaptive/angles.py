"""History-only, invariant angular and action coordinates for a 1:k phase query."""
from common import *
from features import unit,relative_amp,norm_amp,encode
from scipy.stats import rankdata
LAGS=(1,2,4)
def delta(u,h):return u[:,h:]*u[:,:-h].conj()
def basic(u):
    z=u.mean(1)
    return [z.real,z.imag,abs(z),u[:,-1].real,u[:,-1].imag]
def corr(x,y):
    scale=np.sqrt((x*x).mean(1)*(y*y).mean(1))
    return np.divide((x*y).mean(1),scale,out=np.zeros(len(x)),where=scale>1.e-13)
def contrast(x,y,h):
    # iid or disjoint-interval circular association; no supervised or simulated input here
    q=y*x.conj();r=y*x
    a,b=abs(q.mean(1)),abs(r.mean(1))
    i,j=np.triu_indices(x.shape[1],k=h+1)
    xx=(x[:,j]*x[:,i].conj()).imag
    yy=(y[:,j]*y[:,i].conj()).imag
    z=(xx*yy).mean(1)
    value=.25*np.log((a*a+1e-4)/(b*b+1e-4))
    robust=(a*a-b*b)/(a*a+b*b+1.e-4)
    return [value,robust,z,b]
def original_corr(x,y):
    # Covariance of principal values, Pearson correlation, JS and Fisher-Lee.
    X=np.angle(x);Y=np.angle(y)
    X=X-X.mean(1,keepdims=True);Y=Y-Y.mean(1,keepdims=True)
    a=(x*x.mean(1,keepdims=True).conj()).imag
    b=(y*y.mean(1,keepdims=True).conj()).imag
    i,j=np.triu_indices(x.shape[1],k=1)
    return [(X*Y).mean(1),corr(X,Y),corr(a,b),
       corr((x[:,j]*x[:,i].conj()).imag,(y[:,j]*y[:,i].conj()).imag)]
def radial(x,y,h,k=2):
    # Midpoint radial and tangential displacement in units of mean action.
    def pair(z):
        p=z[:,:-h];q=z[:,h:]
        scale=np.maximum(np.mean(abs(z)**2,1,keepdims=True),1.e-20)
        return ((q*p.conj()).imag/scale,.5*(abs(q)**2-abs(p)**2)/scale)
    sx,rx=pair(x);sy,ry=pair(y)
    vx=(sx*sx-rx*rx).mean(1)
    vy=(sy*sy-ry*ry).mean(1)
    c=(sx*sy).mean(1)
    return [k*k*vx,vy,k*c,np.log(((sy-k*sx).var(1)+1.e-5)/((k*k*rx.var(1)+ry.var(1))+1.e-5))]
def exchange(a,b,u,v,placebo=False,k=2):
    """Project noisy action increments on sin and cos of the relative slow angle.
    Recover the frame-relative complex coupling through a small regularized solve."""
    tot=np.maximum((a*a+2*b*b).mean(1,keepdims=True),1e-20)
    I=a*a/tot;J=b*b/tot
    w=v*u.conj()**k
    w=w*w[:,[-1]].conj()
    dI=np.diff(I);dJ=np.diff(J)
    z=(dI+2*dJ if placebo else dJ-2*dI)/5.
    K=I*np.sqrt(J/2.)
    V=K*w
    V=.5*(V[:,1:]+V[:,:-1])
    x,y=V.imag,V.real
    xx,xy,yy=(x*x).sum(1),(x*y).sum(1),(y*y).sum(1)
    cx,cy=(x*z).sum(1),(y*z).sum(1)
    ridge=.25*(xx+yy)+.0001
    det=(xx+ridge)*(yy+ridge)-xy*xy
    alpha=((yy+ridge)*cx-xy*cy)/det
    beta=((xx+ridge)*cy-xy*cx)/det
    r=np.sqrt(J[:,-1]*.5)
    s=I[:,-1]/(2*np.sqrt(2*J[:,-1]+.02))
    return [cx,cy,xx,xy,yy,alpha,beta,2*r*alpha,s*alpha,(s-2*r)*alpha,z.sum(1),np.sqrt((z*z).mean(1))]
def stats(past,k=2):
    assert past.ndim==3 and past.shape[1:]==(12,2)
    x,y=past.transpose(2,0,1)
    u,v=unit(x),unit(y)
    X=u**k;Y=v
    p=np.abs(x);r=np.abs(y)
    nx,ny=norm_amp(x),norm_amp(y)
    ax,ay=relative_amp(x,nx),relative_amp(y,ny)
    ratio=np.log(nx[:,0]/ny[:,0]).clip(-4.,4.)
    env=[ratio]
    for e in (ax,ay):env.extend([e[:,-1],e[:,-3:].mean(1),e.std(1),np.diff(e).std(1)])
    ret=dict(env=env,base=[],slow=[],plus=[],cov=[],radial=[],wrong=[],slow1=[],xfer=exchange(p,r,u,v),
             null=exchange(p,r,u,v,True),wrongx=exchange(p,r,u,v,k=1))
    for h in LAGS:
        f,g=delta(X,h),delta(Y,h)
        w=delta(u,h)
        ret['base']+=basic(f)+basic(g)
        ret['slow']+=basic(g*f.conj())
        ret['slow1']+=basic(g*w.conj())
        ret['plus']+=contrast(f,g,h)
        ret['cov']+=original_corr(f,g)
        ret['radial']+=radial(x,y,h,k)
        ret['wrong']+=contrast(w,g,h)
    out={k:np.column_stack(a) for k,a in ret.items()}
    a=u*u[:,[-1]].conj();b=v*v[:,[-1]].conj()
    out['raw']=np.column_stack([a[:,:-1].real,a[:,:-1].imag,b[:,:-1].real,b[:,:-1].imag,ax,ay,ratio])
    assert all(np.isfinite(v).all() for v in out.values())
    return out
PARTS={'raw':('raw',),'sep':('env','base'),'slow':('env','base','slow'),
    'counter':('env','base','slow','plus'),'corr':('env','base','slow','cov'),
    'joint':('env','base','slow','plus','cov'),
    'physics':('env','base','slow','plus','xfer'),
    'corr_x':('env','base','slow','cov','xfer'),
    'corr_r':('env','base','slow','cov','radial'),
    'plus_r':('env','base','slow','plus','radial'),
    'conserve':('env','base','slow','plus','null'),
    'wrong':('env','base','slow1','wrong','wrongx'),
    'drift':('env','base','slow','xfer')}
def fixed(d,mode):
    if mode not in PARTS:return d[mode]
    return np.column_stack([d[k] for k in PARTS[mode]])
def diagnostics(d,p):
    def auc(x,label):
        n=int(label.sum())
        return (rankdata(x)[label].sum()-n*(n+1)/2)/(n*(len(x)-n))
    out=[]
    for h,j in zip(LAGS,range(3)):
        for key,names in [('cov',['principal_cov','pearson','JS','FL']),('plus',['J','ratio','disjoint','sum_abs'])]:
            for k,name in enumerate(names):
                x=d[key][:,4*j+k]*(-1 if name=='sum_abs' else 1)
                y=p['shared']
                out.append(dict(lag=h,feature=name,auc=auc(x,y),shared=x[y].mean(),indep=x[~y].mean()))
        x=d['slow'][:,5*j+2]
        out.append(dict(lag=h,feature='slow_abs',auc=auc(x,y),shared=x[y].mean(),indep=x[~y].mean()))
    return out
def check():
    rng=np.random.default_rng(30001000)
    z=rng.normal(size=(500,12,2))+1j*rng.normal(size=(500,12,2))
    d=stats(z)
    rot=np.exp(1j*rng.uniform(-3.,3.,(500,1,2)))
    e=stats(z*rot*rng.uniform(.1,10.,(500,1,1)))
    err=max(abs(d[k]-e[k]).max() for k in d)
    assert err<1.e-10,err
    u,v=unit(z).transpose(2,0,1)
    a,b=delta(u**2,1),delta(v,1)
    i,j=np.triu_indices(a.shape[1],1)
    lhs=abs((a*b.conj()).mean(1))**2-abs((a*b).mean(1))**2
    rhs=4*((a[:,j]*a[:,i].conj()).imag*(b[:,j]*b[:,i].conj()).imag).sum(1)/(a.shape[1]**2)
    diff=max(abs(lhs-rhs));assert diff<1e-12,diff
    zeros=stats(np.zeros((3,12,2),complex))
    record('angle_checks',dict(invariance=err,identity=diff,zeros_finite=all(np.isfinite(x).all() for x in zeros.values()),
          features={k:fixed(d,k).shape[-1] for k in PARTS}))
    print(err,diff)
if __name__=='__main__':check()
