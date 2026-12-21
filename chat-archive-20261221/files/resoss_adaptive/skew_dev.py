"""Independent development of a calibrated, normalized, odd density head."""
from skew_inference import *
from phaseop_tangent import _micro
from scipy.optimize import minimize
from scipy.special import logsumexp
EXTRA=dict(
 I=Spec(m=3,K=6,tau=.72,nu=.4,heat=1.),
 J=Spec(m=3,K=6,tau=.72,nu=.4,heat=1.75),
 K=Spec(m=3,K=8,tau=.96,nu=.5,heat=1.),
 L=Spec(m=3,K=8,tau=.96,nu=1.,heat=1.5),
 M=Spec(m=2,K=8,tau=.96,nu=.5,heat=1.5),
 N=Spec(m=3,K=12,tau=1.2,nu=.5,heat=1.5),
 O=Spec(m=3,K=8,tau=.96,nu=.0,heat=1.5),
 P=Spec(m=3,K=16,tau=.72,nu=.2,heat=1.25))
SPEC={**DESIGNS,**EXTRA}
def feature(z,t,d):
    # Input only. The relative angle is the slow internal resonance phase.
    r=abs(z)
    psi=np.angle(z[:,1])-d.m*np.angle(z[:,0])
    s=np.sin(psi)*t[:,0]
    return np.column_stack([np.ones(len(z)),r[:,0]-.95,r[:,1]-.95,abs(t[:,0])-.4,abs(t[:,1])-.4,
                       s,np.cos(psi)*t[:,0],np.sin(psi)*t[:,1],np.cos(psi)*t[:,1],
                       t[:,0]*t[:,1],r[:,0]*s,abs(t[:,0])*s])
def trainrow(z,t,d,s,extra=True):
    e,c=draws(len(t),d,s)
    y=physical(z,t,e,c,d)
    lam=y['phi'][:,-1]
    w=stack(y['end']*phasor(-lam[:,None]*d.freq))
    E,V,B=base_state(z,t,d,lam)
    r=w-E-B
    K=templates(z,t,d)
    va,ka=micro(z,t,d,lam)
    if abs(va-V).max()>1.e-6:raise ArithmeticError('center')
    K=np.concatenate([K,ka[:,None]],1)
    P=np.linalg.inv(V)
    F=lambda u:contraction(K,P,u)
    h=dict(raw=F(r),vis=feature(z,t,d),peak=y['peak'])
    if not extra:return h
    p,q,R=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
    h['thermal']=F(p-q)
    shift=q-E-B
    h['pos']=F(shift+p-q)
    h['neg']=F(shift+q-p)
    h['slow']=F(heat_sample(prepare(z,t,d),y))
    h['tangent']=F(first(z,t,d,e,c,lam)[0])
    avg=(c.mean((1,2)))[:,None,None]
    def flip(v):
        u=physical(z,t,-e,v,d,False)
        return F(stack(u['end']*phasor(-lam[:,None]*d.freq))-E-B)
    h['anti']=flip(c)
    h['pair']=flip(2.*avg-c)
    return h
def generate(d,s,n):
    z,t=conditions(n,s)
    return join([trainrow(z[i:i+1024],t[i:i+1024],d,s+10+i//1024)for i in range(0,n,1024)])
def head(dataset,j,key,b=1.):
    F=lambda k:clipped(dataset[k][:,j],b)
    v=F('raw')
    if key in ('anti','pair'):
        return np.stack([v,F(key)],1),.5*(v+F(key))
    if key=='plain':u=v*0.
    elif key=='sym':u=.5*(F('pos')-F('neg'))
    else:u=F(key)
    return v[:,None],v-u
def train(data,j,key,n,b=1.,ridge=0.,inp=1,center=0.):
    r,u=head(data,j,key,b)
    X=data['vis'][:n,:inp]
    r=r[:n];u=u[:n]
    coeff=X.T@u/n
    start=np.zeros(inp);start[0]=center
    regular=ridge*np.ones(inp)
    regular[0]=ridge*.05
    def cost(a):
        z=(X@a)[:,None]*r
        penalty=.5*np.dot(regular,(a-start)**2)
        f=(np.logaddexp(z,-z)-np.log(2.)).mean()-a@coeff+penalty
        g=X.T@np.mean(np.tanh(z)*r,axis=1)/n-coeff+regular*(a-start)
        return f,g
    h=minimize(cost,start,jac=True,method='L-BFGS-B',bounds=[(-3.,3.)]*inp,
                   options=dict(ftol=1.e-14,gtol=1.e-10,maxiter=160))
    return h.x
def pilot(k,n=2048,nt=8192):
    i=list(SPEC).index(k)
    s=3970400000+40000*i
    d=SPEC[k]
    t0=time.perf_counter()
    h=generate(d,s,nt)
    a0=time.perf_counter()
    b=holdout(d,s,n)
    z=b['z'];t=b['t'];Y=b['end'][:,0]
    # Higher heating and weaker clock => fewer posterior integration points.
    size=384 if d.nu>0 else 1
    a=posterior(z,t,d,Y,size=size)
    a['X']=feature(z,t,d)
    dt=time.perf_counter()-a0
    dest=ROOT/'skew_dev_cache'/f'angles_{k}.npz'
    dump(dest,dict(h=h,a=a,Y=Y,s=s))
    names,x=probe(a)
    q=guarded(x,Y);rows=[]
    for j,name in enumerate(names):
        v=q[:,j]-q[:,1]
        rows.append(dict(group=k,n=n,method=name,mean=v.mean(),se=v.std(ddof=1)/sqrt(n),raw=(x[:,j]-x[:,1]).mean(),
               elapsed=dt,angles=a['count'].mean(),sat=(b['peak'][:,0]>4.).mean()))
    save('skew_stress_'+k,rows)
    stats=[]
    for l,key in enumerate(('slow','thermal','bridge','angle')):
        for b0 in (.25,1.,4.):
            for mode in ('plain','thermal','tangent','slow','sym','anti','pair'):
                r,u=head(h,l,mode,b0)
                model=train(h,l,mode,nt,b=b0)
                stats.append(dict(group=k,n=nt,method=mode,base=key,clip=b0,signal=u.mean(),se=u.std(ddof=1)/sqrt(nt),
                        ratio=u.var()/r[:,0].var(),beta=model[0],fisher=(r*r).mean()))
    save('skew_stress_train_'+k,stats)
    print(k,'elapsed',round(a0-t0,1),round(dt,1),round(a['count'].mean()),'gains',
          *[round(v['mean']*1000,3)for v in rows if v['method'].endswith('1.0')],flush=True)
def run(worker,total,n=2048,nt=8192):
    for j,k in enumerate(EXTRA):
        if j%total==worker:pilot(k,n,nt)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
