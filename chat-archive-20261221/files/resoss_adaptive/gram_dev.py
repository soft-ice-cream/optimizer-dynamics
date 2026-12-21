"""Development evidence. Influence dispersion for a common population fit per design."""
from gram_control import *
from readrisk_core import pool
from weak_posterior import observable,supervised
from period_store import dump,load
from duoinit_fastlaw import static_law
from origin_supervise import weighted
from scipy.special import roots_legendre
from functools import lru_cache

CASES=[(K,m,la)for K,la in ((12,.0003),(12,.1),(12,1.),(48,.0003),(48,.1),(48,1.),(48,8.64),
         (192,.1),(192,1.),(512,.1),(512,1.))for m in(1,3)]
@lru_cache(None)
def rule(n=32):
    x,w=roots_legendre(n)
    return .5*(x+1.),w*.5
def poisson(t,H,D,L):
    """Stein kernel of a quadratic working likelihood. Neither the weights
    nor their normalizer assume access to the true parameter."""
    a,w=rule(32)
    h=AMP*H;d=AMP**2*D
    z=2.*a-1.
    log=h[:,None]*z-.5*d[:,None]*z**2
    log-=log.max(1,keepdims=True)
    p=w*np.exp(log)
    mu=(p@z)/p.sum(1)
    # Integrate from the nearer tail (relative to the posterior mean).
    pick=np.where(t<mu,-1.,1.)
    y=t[:,None]+(pick-t)[:,None]*a
    dy=y-t[:,None]
    u=(pick-t)*np.sum(w*(y-mu[:,None])*np.exp(dy*(h-d*t)[:,None]-.5*d[:,None]*dy**2),1)
    return mu+u*(AMP*L-h+d*t),mu,u
def study(n,K,m,la,seed,small=False):
    y0,d,y,dy,L,h=pool(n,K,m,la,seed,True)
    x=y0['x'];t=y0['t'];b=la/np.sqrt(K);tau=la/K
    A,T,M,B=coefs(d,m,la,t,x,y0['path'])
    D=static_law(d,m,y,tau)
    h=D['s'].sum(1);r=D['H'].sum((1,2))
    # Underflow in a polynomial moment fit to a narrow posterior is avoided
    # by explicitly bounding only the *working* H and D in the Stein identity.
    scale=np.minimum(1.,24./np.maximum(1.,np.maximum(abs(h)*AMP,r*AMP**2)))
    U,mu,J=poisson(t,h*scale,r*scale,L[:,0])
    g=observable(y,m,tau,True)
    oo=dict(weak=y0['weak'],teacher=y0['teacher'],fixed=y0['fixed'],raw=y0['t'],
           rb=y0['rb'],process=supervised(t,L[:,0],g),
           static=supervised(t,L[:,0],h),poisson=U)
    gg={k:x*(v/b)[:,None]for k,v in oo.items()}
    extra=(.5*t/b)[:,None]*(x-y0['pair'])
    p=dict(A=A,T=T,ant=extra,AZ=y0['pair'][:,:,None]*y0['pair'][:,None,:])
    p.update(gg)
    p.update({'ca_'+k:v for k,v in M.items()})
    p.update({'cb_'+k:v for k,v in B.items()})
    p.update(dict(t=t,x=x,g=g,tm=y0['teacher'],mu=mu,stein=J,sharp=scale))
    return p
def empirical(v):
    return v.swapaxes(0,0).mean(0)
def influence(B,S,u,M):
    r=B-S@u
    x=r-r.mean(0)
    obs=((x@np.linalg.inv(M))*x).sum(1)
    return obs.mean(),np.quantile(obs,.99)
def data(K,m,la,count,start):
    size=2**int(np.log2(min(256,16384//K)))
    assert count%size==0
    a=[]
    for j in range(count//size):
        a.append(study(size,K,m,la,start+j))
    return {k:np.concatenate([z[k]for z in a])for k in a[0]}
def dev(worker=0,total=1,count=4096):
    rows=[];cvs=[]
    for i,(K,m,la)in enumerate(CASES):
        if i%total!=worker:continue
        start=time.perf_counter()
        path=ROOT/'gram_cache'/f'probe_{i}_{count}.npz'
        if not path.exists():
            d=data(K,m,la,count,3070000000+i*20000)
            dump(path,d)
        else:d=load(path)
        tag=dict(i=i,K=K,la=la,m=m,n=count)
        M,B=prior(K,m,la)
        S=empirical(d['A'])
        ev=np.linalg.eigvalsh(S)
        H=empirical(d['T'])
        fit=np.linalg.solve(S,H)
        ref=np.linalg.solve(M,B)
        def row(name,a,x,scale=1.):
            risk,q=influence(x,a,fit,S)
            rows.append(dict(**tag,key=name,dispersion=risk*scale,p99=q*scale,
                 rhs_err=np.linalg.norm(empirical(x)-H),gram_err=np.linalg.norm(empirical(a)-S),
                 fitter=fit@S@fit,proxy=(ref-fit)@S@(ref-fit),
                 raw=ev[0],sharp=np.mean(d['sharp']<1.)))
        for k in ('T','teacher','weak','fixed','rb','raw','process','static','poisson'):
            row(k,d['A'],d[k])
        row('paired',.5*(d['A']+d['AZ']),d['ant'],2.)
        C=d['A']-d['ca_static']
        V=d['T']-d['cb_static']
        for k in ['leading','orthogonal','process']:
            r='orthogonal'if k=='process'else k
            a=d['A']-d['ca_'+k]
            v=d['T']-d['cb_'+r]
            row(k+'_cond',a,v)
            row(k+'_all',a-d['ca_static'],v-d['cb_static'])
            row(k+'_rhs',d['A'],v-d['cb_static'])
        row('static_only',C,V)
        row('nominal_only',d['A'],V)
        for k in [r for r in d if r.startswith('ca_')or r.startswith('cb_')]:
            a=d[k].reshape(count,-1)
            se=a.std(0,ddof=1)/np.sqrt(count)
            mask=se>1.e-12
            cvs.append(dict(**tag,key=k,max_z=abs(a.mean(0)[mask]/se[mask]).max()))
        print(i,K,m,la,round(time.perf_counter()-start,2),{r['key']:round(r['dispersion'],4)for r in rows if r['i']==i
               and r['key']in ('T','paired','static','process','poisson','teacher','leading_all','orthogonal_all')},flush=True)
        save('gram_dev_'+str(worker),rows)
        save('gram_dev_zero_'+str(worker),cvs)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
