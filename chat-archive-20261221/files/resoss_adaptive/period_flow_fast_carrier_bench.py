"""Counterexample and fairer harmonic controls with known static parameters."""
from common import np,time,save
from period_core import draws,TAU,S
from period_shift import mask,smooth,velocity
from period_flow_fast_bounded import parts
from period_flow_fast_carrier import directions,reflect
from period_flow_fast_clock_bench import fit
from posterior_gate import coupling

def check():
    rows=[]
    for m in (1,2,3):
        for K in (3,12,48):
            seed=1458000000+m*10000+K
            n=96
            d=draws(n,K,m,seed)
            d[0][:n//2]=np.random.default_rng(seed+200).uniform(-6.,6.,(n//2,2))
            t=np.linspace(-.8,.8,n)
            y,raw,heat,C,peak=parts(d,m,t)
            z=smooth(d,y)
            v=velocity(z,d,m)*np.sqrt(TAU/(S*K))
            phase=directions(d,m,y,bounded=False)
            bounded=directions(d,m,y)
            err=np.max(abs(v-phase[...,0]))
            if err>1.e-9:raise ArithmeticError(err)
            interior=np.sqrt(2.)*abs(z).max(2)<=4.
            diff=abs(v-bounded[...,0]).max(2)
            if np.max(diff[interior])>1.e-9:raise ArithmeticError('Unsaturated reduction')
            errors=[]
            for s1,s2 in ((1,-1),(-1,1),(-1,-1)):
                chi=s1**m*s2
                reflected=reflect(d,s1,s2)
                x,r,f,B,p=parts(reflected,m,chi*t)
                q=directions(reflected,m,x)
                errors.append(max(np.max(abs(a-b)) for a,b in (
                    (x,y*np.array([s1,s2])),(r,chi*raw),(f,chi*heat),
                    (B,C),(p,peak),(q,chi*bounded))))
            if max(errors)>1.e-9:raise ArithmeticError('Sign covariance')
            rows.append(dict(m=m,K=K,n=n,seed=seed,phase_error=err,
                   bounded_interior=diff[interior].max(),bounded_change=diff.max(),
                   carrier_tail=int((~interior).sum()),sign_error=max(errors)))
    save('period_global_flow_carrier_check',rows)
    print({k:max(r[k] for r in rows)for k in ('phase_error','bounded_interior','bounded_change','sign_error')})

def dataset(m,seed,n):
    bag=[];cost=[]
    for j in range(n//256):
        d=draws(256,12,m,seed+j)
        t,r=coupling(np.random.default_rng(seed+1000+j).normal(size=256))
        y,raw,heat,C,peak=parts(d,m,t)
        shared=mask(d)
        z=smooth(d,y)
        v=velocity(z,d,m)*np.sqrt(TAU/(S*y.shape[1]))
        start=time.perf_counter()
        u=directions(d,m,y)
        cost.append(1000.*(time.perf_counter()-start)/len(y))
        full=np.einsum('nkl,nkl->n',C,u[...,0])
        basic=np.einsum('nkl,nkl->n',C,v)
        mom=np.einsum('nkl,nkl->n',C,u[...,1])
        x,b=z.transpose(2,0,1)
        A,B=abs(x)**2,abs(b)**2
        power=x.conj()**m*b
        G=np.empty((len(y),y.shape[1],3))
        G[:,:,:2]=C*(~shared)[:,None,None]
        G[:,:,2]=C.sum(2)*shared[:,None]
        def mix(features):
            return np.einsum('nkg,nkf->ngf',G,np.stack(features,axis=2)).reshape(len(y),-1)
        if m%2==0:generic=mix([b.real,b.imag])
        else:generic=mix([(x.conj()*b).real,(x.conj()*b).imag,(x*b).real,(x*b).imag])
        # Inverse phase-noise weights and the same static information.
        # Regress real/imaginary resonant monomial and two noise-floor models.
        g,h=d[5].T
        g=g[:,None];h=h[:,None]
        da,db=(d[2]*d[3]).T
        da=da[:,None];db=db[:,None]
        numer=np.stack((g/da,h/db,m*g/da+h/db),-1)
        den=np.stack((g*g*A/da,h*h*B/db,g*g*A/da+h*h*B/db),-1)
        # Ignore the analytic unit floor for the two-column interpolation test.
        def dictionary(floors):
            return np.column_stack([np.einsum('nkg,nkg,nk->ng',G,numer/(a+den),v)
                         for v in (power.real,power.imag) for a in floors])
        row=dict(smooth=r*(heat+basic),heat=r*heat,carrier=r*(heat+full),
                 momentum=r*(heat+mom),generic=r[:,None]*generic,
                 impulse=r[:,None]*mom[:,None],
                 weighted=r[:,None]*dictionary((.25,4.)),
                 matched=r[:,None]*dictionary((1.,)),
                 shared=shared,peak=peak)
        bag.append(row)
    return {k:np.concatenate([r[k]for r in bag]) for k in bag[0]},np.median(cost)

def benchmark():
    rows=[]
    for m in (1,2,3):
        seed=1458100000+m*100000
        train,_=dataset(m,seed,32768)
        dev,ms=dataset(m,seed+10000,32768)
        methods={k:dev[k]for k in ('smooth','heat','carrier','momentum')}
        for k in ('generic','impulse','weighted','matched'):
            for n in (2048,32768):
                w=fit(train[k][:n],train['heat'][:n],.002 if k!='generic' else .05)
                methods[k+'_'+str(n)]=dev['heat']+dev[k]@w
        for group in ('all','shared','independent'):
            keep=(np.ones(len(dev['smooth']),bool) if group=='all' else (dev['shared']==(group=='shared')))
            b=dev['smooth'][keep]
            for name,x in methods.items():
                z=x[keep]
                ratio=z@z/(b@b)
                se=(z*z-ratio*b*b).std(ddof=1)/np.sqrt(len(b))/np.mean(b*b)
                rows.append(dict(m=m,group=group,method=name,n=len(b),origin=seed,dev=seed+10000,
                         ms_carrier=ms,ratio=ratio,se=se,largest_share=max(z*z)/(z@z)))
        print(m,[(r['method'],round(r['ratio'],4),round(r['se'],4))for r in rows
                  if r['m']==m and r['group']=='all'],flush=True)
        save('period_global_flow_carrier_dev',rows)
if __name__=='__main__':check();benchmark()
