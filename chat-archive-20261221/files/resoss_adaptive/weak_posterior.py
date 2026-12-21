"""Near-prior posterior supervision on a shrinking physical window.

All proxy scores are observable. Every score except the proxy has an exact
weak identity with the full finite simulator. Pairing makes hard-to-estimate
differences comparable even when the absolute information goes to zero.
"""
from common import *
import origin
from posterior_gate import AMP,coupling
def observable(y,m,tau,mixed=True):
    n,K,_=y.shape
    var=np.clip(np.mean(abs(np.diff(y,axis=1))**2,axis=1)*.25,.018**2,.16**2)
    x=y.mean(1)
    x=x/np.maximum(1.,abs(x)/1.6)
    c=2.**(-.5*(m+1))
    r=1j*c*np.column_stack([m*x[:,0].conj()**(m-1)*x[:,1],x[:,0]**m])
    if not mixed:
        coef=(tau/K)*(np.arange(K)-.5*(K-1))
        return ((np.einsum('nki,k->ni',y,coef)*r.conj()).real/var).sum(1)
    d=.465*.1375
    v=(.5**2+.5*1.75+1.75**2)/3.
    h=np.tile(np.array([[1.,m]]),(n,1))
    C=d*np.eye(4)[None,:,:]+np.zeros((n,1,1))
    u=np.stack([-x.imag*h,x.real*h],-1).reshape(n,4)
    # With prior probability 1/2 the two modes have the same Wiener clock.
    C+=.5*v*(u[:,:,None]*u[:,None,:])*(1.+np.kron(np.eye(2),np.ones((2,2))))
    sig=np.repeat(np.sqrt(var),2,axis=1)
    rho,U=np.linalg.eigh(C/(sig[:,:,None]*sig[:,None,:]))
    W=U/sig[:,:,None]
    p=np.stack([r.real,r.imag],-1).reshape(n,4)
    factor=np.einsum('nij,ni->nj',W,p)
    g=np.einsum('nij,nkj->nki',W,origin.green(rho,K,tau/K)*factor[:,None,:])
    a=(g[:,:,:4:2]+1j*g[:,:,1:4:2])
    return (a[:,1:].conj()*np.diff(y,axis=1)).real.sum((1,2))
def supervised(t,L,G,amp=AMP):
    # t in [-1,1], v and w are Q1,Q2. Return E[t|Y] in conditional mean.
    P=.5*(3.*t*t-1.)
    v=(1.-t*t)*.5
    w=t*v
    return amp*v*L+amp*(G/3.)*(P-amp*w*L)
def simple(n,K,m,b,tau):
    data=origin.draws(n,K,m,b)
    t=coupling(np.random.default_rng(b+3200).normal(size=n))[0]
    y,F=origin.labels(data,m,t,tau,'free')
    yy,U=origin.labels(data,m,t,tau,'fixed')
    if np.max(abs(yy-y))>1.e-10:raise ArithmeticError('Paired forward mismatch')
    g=observable(y,m,tau)
    v=observable(y,m,tau,False)
    z=t/AMP
    base=AMP*g/3.
    q=.5*(1.-z*z)
    w=AMP*q
    tags=dict(proposed=supervised(z,F,g),direct=w*F,
              old=supervised(z,U,g),unadjusted=w*U,cheap=supervised(z,F,v),truth=z)
    # The lower bound uses a measurable candidate. An efficient score that
    # depends on hidden simulator variables cannot be substituted for it.
    a=tags['proposed']
    fields=dict(lower=2*base*a-base*base,upper=a*a,scale=base*base,
                score_lower=2*g*F-g*g,score_upper=F*F,known=U*U,
                scale_low=v*v,weak=2.*g*(U-F))
    for k,label in tags.items():
        fields['M2_'+k]=label**2
        fields['gap_'+k]=(label-base)**2
        fields['ortho_'+k]=base*(label-a)
    return {k:v.mean()/(K*tau*tau)for k,v in fields.items()}
DESIGN=[(12,.0003),(32,.0003),(96,.0003),(256,.0003),(512,.0003),
        (12,.01),(96,.01),(256,.01),(96,.1),(96,.5)]
def run(worker=0,total=1):
    rows=[]
    for idx,(K,la) in enumerate(DESIGN):
        if idx%total!=worker:continue
        started=time.perf_counter()
        for m in (1,3):
            for u in range(18):
                tau=la/K
                seed=1950100000+idx*200000+m*40000+u*512
                n=min(256,max(32,12288//K))
                num=(768+n-1)//n
                group=[simple(n,K,m,seed+j,tau)for j in range(num)]
                vals={k:np.mean([z[k]for z in group])for k in group[0]}
                rows.append(dict(K=K,m=m,la=la,u=u,n=n*num,seed=seed,**vals))
            save(f'weak_posterior_{worker}',rows)
            print(m,K,la,round(time.perf_counter()-started,1),flush=True)
def report(total=1):
    data=sum((table(f'weak_posterior_{w}')for w in range(total)),[])
    out=[]
    for K,la in DESIGN:
        for m in (1,3):
            v=[t for t in data if int(t['K'])==K and int(t['m'])==m and float(t['la'])==la]
            assert len(v)==18 and len({t['u']for t in v})==18
            get=lambda k:np.array([float(z[k])for z in v])
            # Ratio of group means with first-order group delta-method intervals.
            def ratio(x,y):
                t=x.mean()/y.mean()
                d=(x-t*y)/y.mean()
                return ci(t+d)
            for k in list(v[0])[6:]:
                avg,lo,hi=ci(get(k))
                if k.startswith('M2_')or k.startswith('gap_'):
                    x,l,h=ratio(get(k),get('upper'))
                    baseline='upper'
                elif k in ('known','score_upper','score_lower'):
                    x,l,h=ratio(get(k),get('known'))
                    baseline='known'
                else:
                    x,l,h=ratio(get(k),get('upper'))
                    baseline='upper'
                out.append(dict(K=K,m=m,la=la,n=sum(int(t['n'])for t in v),key=k,mean=avg,lo=lo,hi=hi,
                                baseline=baseline,ratio=x,ratio_lo=l,ratio_hi=h))
            print(m,K,la,*['%0.4f'%(get(k).mean()/get('upper').mean())for k in
                         ['lower','M2_direct','M2_old','M2_unadjusted','gap_cheap']],flush=True)
    save('weak_posterior_summary',out)
if __name__=='__main__':{'run':run,'report':report}[sys.argv[1]](*map(int,sys.argv[2:]))
