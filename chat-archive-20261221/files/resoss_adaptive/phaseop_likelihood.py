"""Marginal terminal log scores; no latent clock or test label at prediction.

All densities use the same uniform quadrature mesh in the standardized
clock variable, normalized to unit mass. Evaluations on a finer grid and
outside the principal support are separate from fitting.
"""
from phaseop_fit import *
from scipy.special import logsumexp
from math import log
@lru_cache(48)
def grid(d,size,radius):
    if d.nu==0.:
        w=np.array([0.])
    else:w=np.linspace(-radius,radius,size+1)
    q=-.5*w*w
    if len(w)>1:q[[0,-1]]-=np.log(2.)
    q-=logsumexp(q)
    phi=w*clock_std(d)
    rot=phasor(-phi[:,None]*d.freq)
    return stack(rot),curves(d,phi),q
def parameters(v,lower=.15,upper=8.,maxbias=3.):
    p,h=invert(v)
    V=np.eye(4)+h-outer(p,p)
    s,w=np.linalg.eigh(V)
    fix=(s.min(1)<lower)|(s.max(1)>upper)
    s=np.clip(s,lower,upper)
    V=(w*s[:,None,:])@w.transpose(0,2,1)
    norm=np.sqrt(inner(p,p))
    u=p/np.maximum(norm/maxbias,1.)[:,None]
    return u,V,fix|(norm>maxbias)
def natural(u,V):
    P=np.linalg.inv(V)
    v=mv(P,u)
    intercept=-.5*(np.linalg.slogdet(V)[1]+inner(v,u))
    return np.column_stack([intercept,v,-.5*np.diagonal(P,axis1=-2,axis2=-1),-P[:,TRI[0],TRI[1]]])
def compose(a,preds,uncorrected=False):
    out=[];flags=[]
    # All models share u0+D*C(phi) as the conditional mean curve.
    for name,v in preds.items():
        if name=='resonant':
            p=-a['offset']
            C=a['W']@a['heatcov']@a['W'].transpose(0,2,1)
            flag=np.zeros(len(p),bool)
        elif name=='harmonic':
            p=-a['offset'];C=np.broadcast_to(np.eye(4),a['W'].shape);flag=np.zeros(len(p),bool)
        elif name=='thermal':
            p=np.zeros_like(a['offset'])
            C=a['W']@a['heatcov']@a['W'].transpose(0,2,1)
            flag=np.zeros(len(p),bool)
        elif str(name).startswith('MLE'):
            p,H=invert(v)
            C=np.eye(4)+H-outer(p,p)
            flag=np.zeros(len(p),bool)
            if np.linalg.eigvalsh(C).min()<=0.:raise ArithmeticError('indefinite output')
        else:p,C,flag=parameters(v)
        out.append(natural(p,C));flags.append(flag)
    return np.stack(out,1),np.stack(flags,1)
@njit
def _density(y,ang,shift,prior,W,F):
    n,rep=y.shape[:2];M=F.shape[1]
    out=np.empty((n,rep,M))
    a=np.empty(len(ang));b=np.empty_like(a);c=np.empty_like(a);e=np.empty_like(a)
    buf=np.empty_like(a)
    for l in range(n):
        A=W[l]
        for r in range(rep):
            u,v,t,k=y[l,r]
            for j in range(len(ang)):
                x=ang[j,0]*u-ang[j,1]*v-shift[l,0,j]
                yy=ang[j,1]*u+ang[j,0]*v-shift[l,1,j]
                z=ang[j,2]*t-ang[j,3]*k-shift[l,2,j]
                w=ang[j,3]*t+ang[j,2]*k-shift[l,3,j]
                a[j]=A[0,0]*x+A[0,1]*yy+A[0,2]*z+A[0,3]*w
                b[j]=A[1,0]*x+A[1,1]*yy+A[1,2]*z+A[1,3]*w
                c[j]=A[2,0]*x+A[2,1]*yy+A[2,2]*z+A[2,3]*w
                e[j]=A[3,0]*x+A[3,1]*yy+A[3,2]*z+A[3,3]*w
            for i in range(M):
                f=F[l,i]
                mx=-np.inf
                for j in range(len(ang)):
                    x=a[j];yy=b[j];z=c[j];w=e[j]
                    p=prior[j]+x*(f[1]+f[5]*x+f[9]*yy+f[10]*z+f[11]*w)
                    p+=yy*(f[2]+f[6]*yy+f[12]*z+f[13]*w)+z*(f[3]+f[7]*z+f[14]*w)+w*(f[4]+f[8]*w)
                    mx=max(mx,p);buf[j]=p
                s=0.
                for j in range(len(ang)):
                    if buf[j]>mx-55.:s+=exp(buf[j]-mx)
                out[l,r,i]=mx+log(s)+f[0]
    return out
def likelihood(a,y,d,preds,size=768,radius=7.,include=True):
    angles,U,p=grid(d,size,radius)
    C=stack(a['last'])+a['bias']
    F,flags=compose(a,preds)
    shift=np.repeat(C[:,:,None],len(p),axis=2)
    if include:shift+=np.reshape((a['D'].reshape(4*len(C),-1)@U.T),shift.shape)
    out=_density(y,angles,shift,p,a['W'],F)
    jac=np.linalg.slogdet(a['L'])[1]+2.*np.log(2.*np.pi)
    return out-jac[:,None,None],flags
def score(b,d,preds,size=768,radius=7.,base=True,batch=128):
    keys=list(preds)
    if base:keys+=['slow','det']
    scores=[];clips=[]
    for j in range(0,len(b['z']),batch):
        idx=slice(j,j+batch)
        g,a=input_data(b['z'][idx],b['t'][idx],d)
        assert abs(a['feature']-b['feature'][idx]).max()<1.e-8
        y=b['end'][idx]
        v={k:q[idx]if q is not None else None for k,q in preds.items()}
        p,c=likelihood(a,y,d,v,size,radius)
        if base:
            q,l=likelihood(a,y,d,dict(resonant=None,thermal=None),size,radius,False)
            p=np.concatenate([p,q],2)
            c=np.concatenate([c,l],1)
        scores.append(p);clips.append(c)
    result=np.concatenate(scores)
    if not np.isfinite(result).all():raise ArithmeticError('Nonfinite density')
    return keys,result,np.concatenate(clips)
def direct(a,y,d,v,size,radius):
    ang,U,w=grid(d,size,radius)
    R=unstack(ang)
    p,C,_=parameters(v)
    center=stack(a['last'])+a['bias']+mv(a['L'],p)
    center=center[:,None,:]+(a['D']@U.T).transpose(0,2,1)
    z=stack(unstack(y)[:,:,None,:]*R)-center[:,None]
    V=a['L']@C@a['L'].transpose(0,2,1)
    f=np.einsum('irhj,ijk,irhk->irh',z,np.linalg.inv(V),z)
    return logsumexp(w-.5*f,axis=2)-.5*np.linalg.slogdet(V)[1][:,None]-2.*np.log(2.*np.pi)
def check():
    rows=[]
    for m,i in ((1,0),(2,0),(2,2),(2,6),(3,6),(3,7),(3,11),(3,13),(3,8)):
        d=design(m,i)
        b=load(file(m,i))['test']
        n=48
        g,a=input_data(b['z'][:n],b['t'][:n],d)
        y=b['end'][:n]
        v=np.random.default_rng(3659901000+m*10+i).normal(size=(n,14))*.12
        p=dict(base=0.*v,learn=v,harmonic=None,thermal=None)
        t=direct(a,y,d,v,1024,7.)
        q,c=likelihood(a,y,d,p,1024,7.)
        err=abs(q[:,:,1]-t).max()
        assert err<1.e-8
        fine=likelihood(a,y,d,p,3072,8.)[0]
        for j in (256,512,768,1024,1536):
            x=likelihood(a,y,d,p,j,7.)[0]
            h=abs(x-fine)
            row=dict(m=m,i=i,grid=j,direct=err,worst=h.max(),mean=h.mean(),
                     q99=np.quantile(h,.99),gap=abs((x[:,:,1]-x[:,:,0])-(fine[:,:,1]-fine[:,:,0])).max())
            rows.append(row)
        print(m,i,err,*['%.3g'%r['worst']for r in rows[-5:]],flush=True)
    save('phaseop_likelihood_check',rows)
if __name__=='__main__':check()
