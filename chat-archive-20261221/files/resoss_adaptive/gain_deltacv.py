"""Eliminate a hidden common detuning from physics-assisted posterior labels.

Fit Stein coefficients using a 3D working posterior. The true detuning never
enters the fitting data. Evaluate the resulting polynomial field and derivative
at the simulated detuning. Retains the physical target under misspecification.
"""
from common import *
from gain_detune import raw,CUT,AMP,TAU,draws
from gainlocal_integral import basis,solve
from scipy.special import softmax
from period_store import dump,load
from duo_moments import poly

def functions(x,degree):
    """Boundary-free functions (1-x^2)P_j and exact derivatives."""
    p=np.polynomial.legendre.legvander(x,degree-1)
    u=(1.-x*x)[...,None]*p
    grad=np.arange(degree)*(np.roll(p,1,axis=-1)-x[...,None]*p)-2.*x[...,None]*p
    return u,grad
def loglaw(g,order=10,inner=12):
    """Integrate the two target parameters at predefined detuning nodes."""
    d,w=basis(order)
    n=len(g['I'])
    s=g['s']*AMP;H=g['H']*AMP**2
    c=g['cross']*(CUT*AMP)
    z=np.empty((n,len(d),6))
    z[:,:,0]=d[None,:]*(CUT*g['ss'][:,None]-.5*CUT**2*g['I'][:,None]*d[None,:])
    z[:,:,1:3]=s[:,None,:]-c[:,None,:]*d[None,:,None]
    z[:,:,3:5]=H[:,0:1,:];z[:,:,5]=H[:,1:2,1]
    r=solve(z.reshape(-1,1,6),np.zeros((n*len(d),2)),*basis(inner),*basis(max(16,inner)))
    m=r.reshape(n,len(d),-1)
    q=softmax(m[:,:,9]+w,axis=1)
    mu=m[:,:,4:9]
    score=CUT*g['ss'][:,None]-CUT**2*g['I'][:,None]*d[None,:]-(c[:,None,:]*mu[:,:,:2]).sum(-1)
    return d,q,mu,score
def fit(law,degree=4,pen=.2,ridge=.0001):
    d,q,mu,score=law
    u,h=functions(d,degree)
    x=h[None,:,:]+u[None,:,:]*score[:,:,None]
    center=(q[:,:,None]*mu).sum(1)
    v=(q[:,:,None]*x).transpose(0,2,1)
    G=v@x+(u.T[None]@(q[:,:,None]*u[None]))*pen
    G+=np.eye(degree)[None]*ridge
    B=-np.linalg.solve(G,v@(mu-center[:,None,:]))
    return B,center
def correction(g,B,kind='adjusted',feedback=1.):
    d=g['d']/CUT
    u,h=functions(d,B.shape[1])
    delta=(g['light'][:,:2]-g['t']/AMP)
    cross=CUT*AMP*np.sum(g['cross']*delta,axis=1)
    score=CUT*g[kind]-feedback*cross
    x=h+u*score[:,None]
    return np.einsum('nk,nkj->nj',x,B)
def labels(g,degree=4,pen=.2,kind='adjusted',feedback=1.,order=10,inner=12):
    law=loglaw(g,order,inner)
    B,_=fit(law,degree,pen)
    return g['light']+correction(g,B,kind,feedback)
def check():
    rr=[]
    for m in (1,2,3):
        s=3391000000+m*200000
        n=80
        data=draws(n,12,m,s)
        t=np.random.default_rng(s+500).uniform(-AMP,AMP,(n,2))
        y,g=raw(data,m,t)
        for a in (2,3,4,6):
            d,q,mu,score=loglaw(g,32,32)
            B,M=fit((d,q,mu,score),a,.2)
            u,h=functions(d,a)
            X=h[None]+u[None]*score[:,:,None]
            new=mu+X@B
            e=((new-mu)*q[:,:,None]).sum(1)
            norm=((mu-M[:,None,:])**2*q[:,:,None]).sum((1,2))
            r=((new-M[:,None,:])**2*q[:,:,None]).sum((1,2))
            l=g['d']/CUT
            v,b=functions(l,a)
            direct=np.einsum('nk,nkj->nj',b,B)
            def value(t):return np.einsum('nk,nkj->nj',functions(t,a)[0],B)
            eps=1.e-6
            err=abs((value(l+eps)-value(l-eps))/(2.*eps)-direct).max()
            S={k:v for k,v in g.items()if k in ('s','ss','I','H','cross')}
            b2=fit(loglaw(S,32,32),a,.2)[0]
            rr.append(dict(m=m,degree=a,derivative=err,expect=abs(e).max(),fit=abs(b2-B).max(),
                left=abs(value(np.full_like(l,-1.))).max(),right=abs(value(np.ones_like(l))).max(),
                decrease=(norm-r).min(),ratio=r.mean()/norm.mean()))
    print('max', {k:max(v[k] for v in rr)for k in ('derivative','expect','fit','left','right')})
    print('min improvement',min(v['decrease'] for v in rr))
    save('gain_deltacv_check',rr)
    assert all(max(v[k]for k in ('derivative','expect','fit','left','right'))<1.e-7 and v['decrease']>=-1.e-10 for v in rr)
def diagnostic(m,n=16384):
    import gainlocal as local
    from gainlocal_integral import posterior
    keys=['adjusted','joint','heat']
    outputs=[]
    start=time.perf_counter()
    for j in range(0,n,256):
        s=3392000000+1000000*m+j//256
        d=draws(min(256,n-j),12,m,s)
        t=np.random.default_rng(s+1000).uniform(-AMP,AMP,(len(d[0]),2))
        y,g=raw(d,m,t)
        z=local.equation(y,m)
        estimate=posterior(z)[:,4:9]
        law=loglaw(g)
        x=dict(hard=poly(t/AMP),light=g['light'],base=estimate,classification=(t[:,1]>t[:,0]).astype(float))
        for key in keys:x['S'+key]=g[key]
        for a in (2,4):
            for pen in (0.,.2,1.,4.):
                B,M=fit(law,a,pen)
                x['teacher']=M
                for k in (keys if (a==4 and pen==.2)else ['adjusted']):
                    for f in ((0.,1.)if (a==4 and pen==.2)else (1.,)):
                        q=f'{k}_{a}_{pen}_{f}'
                        x[q]=g['light']+correction(g,B,k,f)
        if j<1024:
            full=loglaw(g,24,24)
            for inner,order in ((6,6),(8,8),(12,10),(16,16)):
                label=labels(g,inner=inner,order=order)
                ref=g['light']+correction(g,fit(full)[0])
                x[f'quad{inner}']=label-ref
        outputs.append(x)
        if (j//256)%16==0:print(m,j,round(time.perf_counter()-start,2),flush=True)
    data={k:np.concatenate([q[k]for q in outputs if k in q])for k in outputs[0]}
    rows=[];stats=[]
    def total(x):return (x*x).sum(1)
    target=data['base'];pre=data['light']
    for k,a in data.items():
        if k in ('base','classification'):continue
        if k.startswith('S') or k.startswith('quad'):
            stats.append(dict(m=m,key=k,n=len(a),second=(a*a).mean(),maximum=abs(a).max()))
            continue
        diff=total(pre-target)-total(a-target)
        x=abs(a-pre)
        st=(a-pre).std(0,ddof=1)/np.sqrt(n)
        value=total(a-target)
        delta=total(a-pre)
        q=k!='light'
        test=(a-pre)*target
        v=abs(test.mean(0))/np.maximum(1.e-16,test.std(0,ddof=1)/np.sqrt(n))
        rows.append(dict(m=m,key=k,n=n,before=total(pre-target).mean(),after=value.mean(),change=diff.mean(),
             gain=diff.mean()/total(pre-target).mean(),sea=diff.std(ddof=1)/np.sqrt(n),
             zmean=(abs((a-pre).mean(0))/np.maximum(st,1.e-16)).max(),zobs=v.max(),
             optimal=.5+.5*diff.mean()/delta.mean()if q else 0.,
             peak=abs(a).max(),p999=np.quantile(value,.999)))
    print(m,[(r['key'], round(r['gain'],4))for r in rows],round(time.perf_counter()-start,2),flush=True)
    save(f'gain_deltacv_dev_{m}',rows)
    save(f'gain_deltacv_score_{m}',stats)
if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:diagnostic(*map(int,sys.argv[1:]))
