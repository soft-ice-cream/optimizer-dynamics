"""Connected one-parameter feature family with an actual physical selection tie.

The injected deployment baseline is a deliberately adverse triangular array.
It satisfies the theorem's error order and is *not* a recommended model.
The empirical profile is solved globally, including endpoints and any active
floor transitions. Hidden nuisance candidates are singletons. Lambda shrinks
so their log-likelihood and score derivatives supply another factor lambda.
"""
from common import np,save,time,sys,ROOT,table
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian,mask
from readrisk_core import feature
from slowpair import basis,proxy
from gramaudit_orbit import four,posterior
from gramaudit_bound import AMP,D1,V1
from gramaudit_moments import SIG_LO,SIG_HI


SEED=3180300000
SIZES=(8,12,16,24,32,48)
REPEATS=256
AMPLITUDE=(1.,8.,32.)
FLOOR=.01


def reverse(d):
    def sign2(x):
        y=x.copy()
        y[:,1]*=-1.
        return y
    def sign3(x):
        y=x.copy()
        y[:,:,1]*=-1.
        return y
    return (sign2(d[0]),sign2(d[1]))+d[2:7]+(sign3(d[7]),d[8],sign3(d[9]))


def observe(d,t,m,K,la):
    b=la/np.sqrt(K)
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    x,_,z=gaussian(d,m,la)[:3]
    s=d[6]**2
    omega=np.pi/(2.*K)
    DCT=np.cos((np.arange(K)+.5)*np.pi/K)*np.sqrt(2./K)
    cn=1./(4.*K**2*np.sin(omega)**2)
    var=(SIG_LO**2+SIG_LO*SIG_HI+SIG_HI**2)/3.+la*cn*(D1+V1*1.15/2.)
    def f(y):
        return (y[:,:,0].real-y[:,:,0].real.mean(1,keepdims=True))@DCT/np.sqrt(var)
    fp,fn,f0=f(yp),f(yn),f(z)
    gp=AMP/3.*feature(yp,m)[:,0]
    gn=AMP/3.*feature(yn,m)[:,0]
    plus,minus=proxy(x,z,t,m,la)
    ap,an=f(plus),f(minus)
    nodes=np.column_stack([d[2]*d[3],d[5][:,0]**2,mask(d)])[:,None,:]
    evidence=basis(z,x,s,nodes,m,la)
    mu,nu=posterior(evidence,t,*four(t),AMP*b)
    # Differences divided by b are formed only after canceling common terms.
    q0=.5*(gp+gn)-.5*(mu+nu)/b
    q1=.5*(gp*fp+gn*fn)-.5*(mu*ap+nu*an+t*((fp-fn)-(ap-an)))/b
    err=(fp-fn)-(ap-an)
    return np.column_stack([q0,q1,.5*(fp+fn),.5*(fp*fp+fn*fn),f0,err/b])


def profile(q0,q1,r,s):
    # gamma in [0,1], feature (1-gamma)-gamma*F. Candidates consist of
    # endpoints, the unconstrained stationary point, and floor boundaries.
    z0=s*q0-r*q1
    z1=q1-r*q0
    d=1.+2.*r+s
    middle=(1.+r)/d
    width=np.sqrt(np.maximum(0.,(1.+r)**2-(1.-FLOOR)*d))/d
    critical=np.divide(-z1,z0-z1,out=np.zeros_like(z1),where=z0!=z1)
    candidates=np.clip(np.column_stack([np.zeros_like(r),np.ones_like(r),critical,
                                        middle-width,middle+width]),0.,1.)
    u=candidates
    V=np.maximum(FLOOR,(1.-u)**2-2.*u*(1.-u)*r[:,None]+u*u*s[:,None])
    Q=(1.-u)*q0[:,None]-u*q1[:,None]
    utility=Q*Q/V
    choice=np.argmax(utility,axis=1)
    idx=np.arange(len(r)),choice
    return u[idx],-Q[idx]/V[idx],utility[idx],V[idx]<=FLOOR


def check():
    rng=np.random.default_rng(SEED+5)
    q0,q1=rng.normal(size=(2,100))
    r=rng.normal(size=100)
    s=r*r+np.exp(rng.normal(size=100)*3.)
    u,v,y,z=profile(q0,q1,r,s)
    t=np.linspace(0.,1.,8193)
    V=(1.-t)**2-2.*t*(1.-t)*r[:,None]+t*t*s[:,None]
    Q=(1.-t)*q0[:,None]-t*q1[:,None]
    ref=np.max(Q*Q/np.maximum(V,FLOOR),axis=1)
    assert np.min(y-ref)>-1.e-9
    rows=[]
    for m in (1,2,3):
        for K in (64,256,1024):
            key=SEED+m*2000+K
            d=draws(16,K,m,key)
            t=rng.uniform(-1.,1.,16)
            la=.004/np.sqrt(K)
            a=observe(d,t,m,K,la)
            b=observe(reverse(d),-t,m,K,la)
            err=np.max(abs(b-a*np.array([-1.,-1.,1.,1.,1.,1.])))
            assert err<1.e-7,(m,K,err)
            rows.append(dict(m=m,K=K,la=la,seed=key,parity=err,profile=np.max(ref-y)))
    save('gramaudit_selection_check',rows)
    print('profile',np.max(ref-y),'symmetry',max(z['parity']for z in rows),flush=True)


def study(i,n):
    K=n*n
    m=1
    key=SEED+10000+i*20000
    la=.004/np.sqrt(K)
    size=min(128,16384//K)
    total=n*REPEATS
    assert 3*((total+size-1)//size)<20000 and key+20000<3180500000
    allz=[]
    for j,k in enumerate(range(0,total,size)):
        l=min(size,total-k)
        seed=key+3*j
        d=draws(l,K,m,seed)
        t=np.random.default_rng(seed+1).uniform(-1.,1.,l)
        allz.append(observe(d,t,m,K,la))
    z=np.concatenate(allz)
    noise=z[:,:2]
    F=z[:,4]
    shift=z[:,3]-F*F
    nu=1.+np.mean(shift)
    nuse=shift.std(ddof=1)/np.sqrt(total)
    # To eliminate self-influence when reporting risks, each replicate uses
    # a leave-one-replicate-out normalizer for the physical second moment.
    actual=1.+(shift.sum()-shift.reshape(REPEATS,n).sum(1))/(total-n)
    ratio=1.-1./np.sqrt(n)
    assert np.max(actual*ratio**2)<1.
    r0,r1,r,s=z.reshape(REPEATS,n,-1).mean(1)[:,:4].T
    empirical_var=np.var(1.-F*F,ddof=1)
    baseline=2.*np.sqrt(K)*(noise[:,0]-noise[:,1])
    out=[]
    for amplitude in AMPLITUDE:
        a=amplitude/np.sqrt(K)
        q0=r0+a*(1.+ratio*r)
        q1=r1+a*(r+ratio*s)
        u,v,loss,hits=profile(q0,q1,r,s)
        G=(1.-u)**2+u*u*actual
        pop=a*((1.-u)-u*ratio*actual)
        best=-pop/G
        selection=np.sqrt(n)*(1.-(pop/a)**2/G)
        fit=n*G*((v-best)/a)**2
        fixed=n*(q0/a-1.)**2
        score=np.sqrt(n)*((q0/a)**2-(q1/a)**2/s-1.+ratio**2*actual)
        wrong=np.sum(u==1.)
        edge=np.sum(u==0.)
        check=np.std(1.-F*F+baseline/amplitude,ddof=1)
        row=dict(i=i,m=m,K=K,la=la,n=n,repeats=REPEATS,seed=key,amplitude=amplitude,
                 scale=a,actual=nu,actual_se=nuse,base_l2=np.sqrt(K*np.mean(noise**2)),
                 proxy_var=empirical_var,cross=np.corrcoef(1.-F*F,baseline)[0,1],
                 score_sd=score.std(ddof=1),leading_sd=check,correct=int(edge),wrong=int(wrong),
                 interior=int(REPEATS-edge-wrong),hits=int(hits.sum()),choice=wrong/REPEATS)
        for name,x in (('selection',selection),('fit',fit),('fixed',fixed)):
            row[name]=x.mean()
            row[name+'_se']=x.std(ddof=1)/np.sqrt(REPEATS)
        out.append(row)
    return out


def main(worker):
    rows=[]
    start=time.perf_counter()
    for i,n in enumerate(SIZES):
        if i%2!=worker:continue
        z=study(i,n)
        rows+=z
        print(i,n,[(q['amplitude'],q['wrong'],q['interior'])for q in z],
              round(time.perf_counter()-start,1),flush=True)
        save('gramaudit_selection_'+str(worker),rows)


def summary():
    rows=table('gramaudit_selection_0')+table('gramaudit_selection_1')
    assert len(rows)==len(SIZES)*len(AMPLITUDE)
    save('gramaudit_selection',sorted(rows,key=lambda x:(float(x['amplitude']),int(x['n']))))


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='summary':summary()
    else:main(int(sys.argv[1]))
