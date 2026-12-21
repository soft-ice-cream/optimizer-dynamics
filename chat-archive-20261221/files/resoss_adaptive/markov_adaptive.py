"""Refine normalizers for sharply concentrated off-centre model posteriors.

Numerical revision after the stress test. No network/parameter updates here.
Center and widths are inferred from the measured path, not its parameters.
"""
from markov_study import *
from markov_periodic import matrices,exact_log,statistics,evalgrid,counts
from markov_quad import center as initial,rule
from period_core import njit
from scipy.special import logsumexp
from math import sqrt
@njit
def at(r,T,u,v):
    x,y=exact_log(r,matrices(u,v))
    return x+T*y-.5*(u+v)
@njit
def step(p,center,width):
    # p denotes values at [0,0], [1,0], [2,0], [0,1], [0,2], [1,1].
    # Positive differences are well defined at both parameter boundaries.
    f=p[0]
    da=.5*(4.*p[1]-p[2]-3.*f)
    db=.5*(4.*p[3]-p[4]-3.*f)
    A=2.*p[1]-p[2]-f;C=2.*p[3]-p[4]-f
    B=p[1]+p[3]-p[5]-f
    A=max(.0001,A);C=max(.0001,C)
    cap=.97*sqrt(A*C)
    B=max(-cap,min(cap,B))
    det=A*C-B*B
    # Project the quadratic maximizer onto the intersecting halfplanes.
    x=(C*da-B*db)/det;y=(A*db-B*da)/det
    low=-center/width
    if x<low[0] or y<low[1]:
        s=low[0];t=max(low[1],(db-B*s)/C)
        a0=low[1];b0=max(low[0],(da-B*a0)/A)
        val=da*s+db*t-.5*(A*s*s+C*t*t+2.*B*s*t)
        val2=da*b0+db*a0-.5*(A*b0*b0+C*a0*a0+2.*B*b0*a0)
        if val2>val:x=b0;y=a0
        else:x=s;y=t
    x=min(4096.,max(-4096.,x));y=min(4096.,max(-4096.,y))
    u=np.array([x,y])
    v=np.array([sqrt(C/det),sqrt(A/det)])
    c=np.maximum(0.,np.minimum(49.,center+width*u))
    if c[0]<1.e-9 and da-B*y-A*x<0.:
        v[0]=min(v[0],1./max(1.e-7,-da+B*y+A*x))
    if c[1]<1.e-9 and db-B*x-C*y<0.:
        v[1]=min(v[1],1./max(1.e-7,-db+B*x+C*y))
    return c,v*width
STENCIL=np.array([[0.,0.],[1.,0.],[2.,0.],[0.,1.],[0.,2.],[1.,1.]])
@njit
def refine(r,T,c,s,stencil):
    p=np.empty(6)
    width=s*.02
    for it in range(15):
        for k in range(6):
            x=c[0]+width[0]*stencil[k,0];y=c[1]+width[1]*stencil[k,1]
            p[k]=at(r,T,x,y)
        z,w=step(p,c,width)
        for _ in range(18):
            if at(r,T,z[0],z[1])+1.e-8>=p[0]:break
            z=.5*(z+c)
        if it==14 or np.max(np.abs(z-c)/s)<1.e-4:break
        c=z
    return z,np.clip(w/s,.08,6.)*s
def locate(x):
    c,s=initial(x)
    return refine(statistics(x),len(x)-1,c,s,STENCIL)
def locate_model(d,b):
    c=d['center'].copy();s=d['width'].copy()
    r=d['natural'];radius=s.copy()
    for it in range(16):
        h=.025*np.maximum(.001*s,radius)
        u=c+STENCIL*h
        v=coefficients(*evaluate(np.sqrt(u),b))@r-.5*u.sum(1)
        a,r0=step(v,c,h)
        if np.max(np.abs(a-c)/s)>3.:
            for _ in range(12):
                f=(coefficients(*evaluate(np.sqrt(a[None]),b))@r)[0]-.5*a.sum()
                if f>=v[0]-1.e-8:break
                a=.5*(a+c)
        radius=np.clip(r0/s,.001,20.)*s
        if np.max(np.abs(a-c)/s)<1.e-4:
            c=a;break
        c=a
    return c,radius
def axis(c,s,order=10,span=1.,guard=3,stop=8.,extra=None):
    # Include additional fine intervals near a different fitted mode.
    cuts=np.array([-10.,-5.,-2.,0.,2.,5.,10.])*span
    t=np.sqrt(np.maximum(0.,c+s*cuts))
    breaks=[0.,*t,stop]
    if extra is not None:
        v,w=extra
        breaks+=list(np.sqrt(np.maximum(0.,v+w*cuts)))
    # Avoid creating sliver intervals at nearly coincident proxy modes.
    b=np.unique(np.clip(breaks,0.,stop))
    b=b[np.r_[True,np.diff(b)>1.e-10]]
    b[-1]=stop
    left=[];right=[];wa=[];wp=[]
    if len(b)<2:raise ArithmeticError('No support')
    for l,h in zip(b[:-1],b[1:]):
        z=(.5*(l+h))**2
        central=abs(z-c)<=s*10.*span
        if extra is not None:central=central or abs(z-extra[0])<=extra[1]*10.*span
        if central:
            size=.45 if guard>=7 else (.85 if guard>=5 else 2.)
            cut=np.linspace(l,h,max(1,int(np.ceil((h-l)/size)))+1)
            left.extend(cut[:-1]);right.extend(cut[1:])
        else:
            e=np.linspace(l,h,max(1,int(np.ceil((h-l)/(.8 if guard<6 else .4))))+1)
            wa.extend(e[:-1]);wp.extend(e[1:])
    def section(a,b,order):
        l=np.asarray(a)[:,None];k=np.asarray(b)[:,None]-l
        t,w=rule(order)
        return (l+t*k).ravel(),(w*k).ravel()
    t,w=section(left,right,order)
    if guard>0 and wa:
        u,v=section(wa,wp,guard)
        t=np.r_[t,u];w=np.r_[w,v]
    return t,np.log(w)+.5*np.log(2./np.pi)-.5*t*t
def settings(x,t,center=None,order=10,guard=3,span=1.,stop=8.,extra=None,alt=True):
    c,s=locate(x)if center is None else center
    axes=[axis(c[k],s[k],order,span,guard,stop,None if extra is None else (extra[0][k],extra[1][k]))for k in (0,1)]
    (a,p),(b,q)=axes
    signed=np.vstack([t,np.column_stack([np.repeat(a,len(b)),np.tile(b,len(a))])])
    lp=(p[:,None]+q[None,:]).ravel()
    v=evalgrid(x,signed,0)
    post=v-logsumexp(v[1:]+lp)
    d=dict(center=c,width=s,t=signed,natural=counts(x),x=x,shape=(len(a),len(b)),raw=v,
           ref=post,lp=lp,prob=np.exp(post[1:]+lp))
    if alt:
        q=evalgrid(x,signed,2)
        q-=logsumexp(q[1:]+lp)
        d.update(alt=q,mass=np.exp(q[1:]+lp))
    return d
def one(d,b,refine_grid=True,order=12,guard=5,stop=9.,force=False,span=1.):
    def forecast(d):
        ll=coefficients(*evaluate(d['t'],b))@d['natural']
        out=measure(d,ll)
        return out,ll
    o,p=forecast(d)
    if not refine_grid:return o,False
    a=d['center'];s=d['width']
    z=p[1:]+d['lp']
    extreme=np.max(np.abs((d['t'][1+np.argmax(z)]**2-a)/s))
    # Residual trigger includes disjoint and guard-region modes.
    if not force and (o['tv']<.35 and abs(o['excess'])<3. and o['kl']<1. and extreme<5.):
        return o,False
    c,w=locate_model(d,b)
    h=settings(d['x'],d['t'][0],(a,s),order,guard,span,stop,(c,w),alt='alt'in d)
    return forecast(h)[0],True
def check():
    cases=[(10000,0,100,75),(10000,0,100,59),(10000,10,100,53),
        (10000,0,1,165),(1024,15,1,149),(1024,20,100,136),(1024,14,100,42),
        (1024,0,100,134),(1024,0,100,0),(10000,6,10,18)]
    rows=[]
    for n,r,T,i in cases:
        t,x=sample(seed(n,r)+10000+T,TEST,T)
        b=weights(n,r)
        v=prepared(x[i],t[i],9,extra=False)
        d=settings(x[i],t[i],alt=False)
        f=settings(x[i],t[i],order=16,guard=8,span=.81,stop=10.,alt=False)
        print(n,r,T,i,'center',np.round(d['center'],4),'sd',np.round(d['width'],5),'gain',v['ref'][0],d['ref'][0],f['ref'][0])
        for k in ('N','O','P','G','R','NF','OF','B','I0','F4'):
            o,flag=one(d,b[k])
            w,_=one(f,b[k],order=20,guard=10,stop=10.,span=.8,force=True)
            tv=abs(o['tv']-w['tv']);log=abs(o['gain']-w['gain'])
            rows.append(dict(n=n,r=r,T=T,i=i,key=k,flag=int(flag),old=v['ref'][0],new=d['ref'][0],gain=f['ref'][0],
                    tv=o['tv'],fine=w['tv'],delta=tv,log=log,kl=w['kl'],err=o['gain']-v['ref'][0]))
            if tv>.0003 or log>.1:print(k,tv,log,o['tv'],w['tv'])
    save('markov_adaptive_check',rows)
if __name__=='__main__':check()
