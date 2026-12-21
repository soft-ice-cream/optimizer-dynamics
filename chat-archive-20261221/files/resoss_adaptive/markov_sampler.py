"""Continuous 2D posterior draws using the fitted transition alone.

Grid locations are constructed independently for each density. A nonnegative
bilinear interpolation is a mixture of products of triangular distributions.
An independent Metropolis correction uses exact unnormalized model evaluations.
The prior is a small full-support component. This is a numerical sampler, not
a certified finite-time sample from the exact posterior.
"""
from markov_adaptive import counts,coefficients,evaluate,step,STENCIL
from markov_periodic import evalgrid,sample
from markov_study import weights
from common import *
from scipy.special import logsumexp
class Density:
    def __init__(self,x,model):
        self.x=x
        self.m=model
        self.r=counts(x)
        if isinstance(model,str):
            if model not in ('actual','reference'):raise ValueError(model)
            self.b=.1;self.scale=.1*np.sqrt(.1)
        else:
            u,c=evaluate(np.array([[1.,0.],[0.,1.]]),model)
            self.b=.5*(u[1,1,0]-u[0,0,1])
            self.scale=float(model['scale'])
        if min(self.b,self.scale)<=0:raise ArithmeticError('positive response and scale needed')
    def log(self,t):
        if isinstance(self.m,str):v=evalgrid(self.x,t,0 if self.m=='actual'else 2)
        else:v=coefficients(*evaluate(t,self.m))@self.r
        return v-.5*(t*t).sum(1)
    def guess(self):
        x=self.x;z=x[1:]-x[:-1]
        y=(x[:-1]+.475*z)[:,::-1]*np.array([-1.,1.])
        w=self.b*(y*y).sum(0)
        u=(z*y).sum(0)/np.maximum(w,1.e-13)
        s=self.scale/np.sqrt(np.maximum(w*self.b,1.e-13))
        return np.maximum(0.,u-.5*s*s),s
    def locate(self):
        c,s=self.guess()
        width=s.copy()
        for _ in range(18):
            h=.02*np.maximum(.01*s,width)
            vals=self.log(np.sqrt(c+STENCIL*h))
            a,q=step(vals,c,h)
            for _ in range(10):
                if self.log(np.sqrt(a[None]))[0]>=vals[0]-1.e-8:break
                a=.5*(a+c)
            width=np.clip(q,.005*s,12.*s)
            if np.max(abs(a-c)/s)<.0001:
                c=a;break
            c=a
        return c,width
def mesh1(center,width,parts):
    v=np.array([-14.,-7.,-4.,-2.,-1.,0.,1.,2.,4.,7.,14.])
    pos=np.sqrt(np.maximum(center+width*v,0.))
    a=np.unique(np.r_[0.,np.clip(pos,0.,8.),8.])
    points=[]
    for l,h in zip(a[:-1],a[1:]):
        mid=(.5*(l+h))**2
        if abs(mid-center)<=14.*width:count=parts
        else:count=max(1,int(np.ceil((h-l)*4.)))
        points.append(np.linspace(l,h,count+1)[:-1])
    u=np.r_[np.concatenate(points),8.]
    u=u[np.r_[True,np.diff(u)>1.e-11]];u[-1]=8.
    weights=.5*(np.r_[u[0],u[1:]]-np.r_[u[0],u[:-1]]+np.r_[np.diff(u),0.])
    # Equivalently integral of the triangular basis with peak 1.
    assert np.allclose(weights,.5*(np.r_[u[1:],u[-1]]-np.r_[u[0],u[:-1]]))
    return u,weights
def triangle(a,k,r):
    x=a[k]
    left=x-a[np.maximum(k-1,0)]
    right=a[np.minimum(k+1,len(a)-1)]-x
    t=(left+right)*r
    return np.where(t<left,x-left+np.sqrt(left*t),x+right-np.sqrt(right*(left+right)*(1.-r)))
class Proposal:
    def __init__(self,density,parts=14,prior=.01):
        self.d=density
        self.c,self.s=density.locate()
        (self.a,u),(self.b,v)=[mesh1(c,s,parts)for c,s in zip(self.c,self.s)]
        grid=np.column_stack([np.repeat(self.a,len(self.b)),np.tile(self.b,len(self.a))])
        z=density.log(grid).reshape(len(u),len(v))
        weights=z+np.log(u[:,None])+np.log(v[None])
        self.Z=logsumexp(weights)
        self.q=np.exp(z-self.Z)
        self.prob=np.exp(weights-self.Z)
        self.prob/=self.prob.sum()
        self.p=prior
        # Calculate the exact mean of the bilinear proposal before the prior mixture.
        def cent(x):return (np.r_[x[0],x[:-1]]+x+np.r_[x[1:],x[-1]])/3.
        self.mean=np.array([self.prob.sum(1)@cent(self.a),self.prob.sum(0)@cent(self.b)])
    def draw(self,n,g):
        j=g.choice(self.prob.size,size=n,p=self.prob.ravel())
        u=triangle(self.a,j//len(self.b),g.random(n))
        v=triangle(self.b,j%len(self.b),g.random(n))
        x=np.column_stack([u,v])
        prior=g.random(n)<self.p
        x[prior]=abs(g.normal(size=(prior.sum(),2)))
        return x
    def logpdf(self,x):
        def proj(t,k):
            a=x[:,k]
            i=np.clip(np.searchsorted(t,a)-1,0,len(t)-2)
            s=np.clip((a-t[i])/(t[i+1]-t[i]),0.,1.)
            return i,s
        i,u=proj(self.a,0);j,v=proj(self.b,1)
        q=(1.-u)*((1.-v)*self.q[i,j]+v*self.q[i,j+1])+u*((1.-v)*self.q[i+1,j]+v*self.q[i+1,j+1])
        q[(x>8.).any(1)]=0.
        p=self.p*(2./np.pi)*np.exp(-.5*(x*x).sum(1))
        return np.log(p+(1.-self.p)*q)
    def sample(self,n,seed,warm=8):
        g=np.random.default_rng(seed)
        x=self.draw((warm+1)*n,g)
        logs=(self.d.log(x)-self.logpdf(x)).reshape(warm+1,n)
        if not np.isfinite(logs).all():raise ArithmeticError('weights')
        index=np.zeros(n,dtype=int);i=np.arange(n)
        accept=[]
        for k in range(1,warm+1):
            flip=np.log(g.random(n))<logs[k]-logs[index,i]
            index[flip]=k
            accept.append(flip.mean())
        signs=np.where(g.integers(0,2,(n,2)),1.,-1.)
        sample=x.reshape(warm+1,n,2)[index,i]*signs
        w=np.exp(logs-logsumexp(logs))
        diagnostic=dict(accept=np.mean(accept),initial=(index==0).mean(),ess=1./(np.sum(w*w)*logs.size),
                 maxweight=(logs-self.Z).max(),logZ=self.Z)
        return sample,diagnostic
def standalone(observation,model,n=1024,seed=0,warm=8,parts=14):
    return Proposal(Density(observation,model),parts).sample(n,seed,warm)
def verify():
    from markov_rescore import grid
    from markov_response import coefficients
    from markov_rivals import evaluate
    rows=[]
    for n,r,T,i in ((1024,14,100,42),(10000,0,1,0),(10000,2,10,5),(10000,4,100,8)):
        from markov_study import seed
        t,x=sample(seed(n,r)+10000+T,192,T)
        x=x[i]
        b=weights(n,r)
        for j,key in enumerate(('N','O','reference','actual')):
            model=b.get(key,key)
            d=Density(x,model)
            a=Proposal(d)
            y,q=a.sample(8192,3990100000+n+100*T+j)
            alt=Proposal(d,26)
            # The target does not use t. Reference quadrature is diagnostic only.
            z,_=grid(x,t[i],1)
            if not isinstance(model,str):
                from markov_adaptive import settings,locate_model
                z=settings(x,t[i],(z['center'],z['width']),20,8,.81,10.,locate_model(z,model),False)
            p=abs(z['t'][1:])
            logz=d.log(p)+.5*(p*p).sum(1)+z['lp']
            mu=np.exp(logz-logsumexp(logz))@p
            row=dict(n=n,r=r,T=T,i=i,key=key,**q,muerr=abs(np.abs(y).mean(0)-mu).max(),
                     diff=abs(a.mean-alt.mean).max(),grid=abs(a.Z-alt.Z),recheck=abs(a.mean-mu).max(),
                     drawmax=abs(y).max())
            print(key,n,T,*[round(row[k],7)for k in ('accept','ess','muerr','diff','grid','recheck')],flush=True)
            assert row['grid']<.05 and row['accept']>.85 and row['ess']>.7 and row['recheck']<.001
            rows.append(row)
    save('markov_sampler_check',rows)
if __name__=='__main__':verify()
