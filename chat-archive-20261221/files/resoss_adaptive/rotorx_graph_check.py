"""Independent checks of the all-lag nuisance constraints."""
from rotorx_graph_learn import *
from rotorx_resonant import designs
def rows(m,h=H):
    v=graph.design(m,h,'full')[0]
    l,k,i,j=v.T
    d=j-i
    # Exact point-law signal covariance in every signed orientation.
    a=np.minimum(j,j+k);b=np.maximum(j,j+k)
    t=np.maximum(0,np.minimum(i+l,b)-np.maximum(i,a))
    overlap=t*np.sign(k)
    return v,l,k,d,overlap
def identity():
    rng=np.random.default_rng(2316220000)
    out=[]
    for m in (2,3,4):
        v,l,k,d,t=rows(m)
        B,names=graph.bank(m,H)
        C=B['full']
        J=graph.layout(m,H,'full')[1]
        base=graph.layout(m,H,'full')[2]
        q=graph.covariance(m,H,'full',1.,1.6,0.)
        err=0.
        for _ in range(20):
            a,b=rng.random(2)*.3
            c=np.sqrt(a*b)*rng.uniform(-1.,1.)
            beta=rng.uniform(-np.pi,np.pi)
            z=gaussian(rng,(2*H+1,))
            r=np.cos(beta*(l-m*k))*np.exp(-.5*(a*l+b*abs(k)))
            y=(z[l-k-d+H]*z[-d+H].conj()).real+r*np.exp(t*c)
            ref=np.exp(-m*a-b)*np.expm1(c)
            err=max(err,np.max(abs(y@C-ref)))
        if err>1.e-10:raise ArithmeticError('point moments')
        # Embed every basic stencil and compare in the same tangent law.
        P=np.zeros((len(v),2*len(designs(m))))
        index={tuple(t):j for j,t in enumerate(v)}
        r0=len(designs(m))
        for h,(s,p,f)in enumerate(designs(m)):
            for l0,k0,scale in ((2*m,2,1.),(2*m-2,0,-1.)):
                for i,j,w in ((s,s-1,1.),(s,s+f,-1.),(s+p,s-1,-1.),(s+p,s+f,1.)):
                    P[index[l0,k0,i,j],h]+=scale*w
                    P[index[l0,k0,H-1-i-l0,H-1-j-k0],h+r0]+=scale*w
        assert np.max(abs(J@P-base[:,None]))<1.e-10
        W=graph.design_weight(m)[0]
        cov=P.T@q@P
        w0=C[:,names.index('balanced')]
        out.append(dict(m=m,exact=err,design=abs(J@P-base[:,None]).max(),uniform=cov.mean(),
            original=W@cov@W,full=w0@q@w0,relative=1.-(w0@q@w0)/(W@cov@W)))
        print('identity',out[-1],flush=True)
    write('graph_identity',out)
def scaling(n=32768):
    rng=np.random.default_rng(2316220001)
    data=[]
    for m in (2,3,4):
        B,labels=graph.bank(m,H)
        p=B['full']
        cov=graph.covariance(m)
        theory=(p*(cov@p)).sum(0)
        z=[]
        for sl in parts(n,384):
            r=sl.stop-sl.start
            e=.0005
            b=rng.uniform(-1.6,1.6,size=(r,1))
            def wave(k):
                P=np.cumsum(rng.normal(size=(r,H)),axis=1)*k*e
                M=e*np.sqrt(2.)*gaussian(rng,(r,H))
                return (char(k*b*np.arange(H))*(char(P)+M))[:,:,None]
            vals=graph.evaluate(wave(1),wave(m),m)
            z.append(np.column_stack([vals['full_'+k]for k in labels])/e**2)
        v=np.concatenate(z)
        for j,k in enumerate(labels):
            obs=v[:,j]
            a=dict(m=m,key=k,n=n,expected=theory[j],actual=obs.var(ddof=1),
                    relative=obs.var(ddof=1)/theory[j]-1.,z=obs.mean()/obs.std(ddof=1)*np.sqrt(n))
            data.append(a)
        print('scaling',m,max(abs(r['relative'])for r in data if r['m']==m),flush=True)
    write('graph_scaling',data)
    if max(abs(r['relative'])for r in data)>.12:raise ArithmeticError('variance')
def population(n=24576):
    rows=[]
    cases=(('white',.01,.04,'mixed'),('colored',.03,.28,'mixed'),('window',.015,.15,'mixed'),
           ('jitter',.01,.2,'mixed'),('colored',.02,.12,'action'),('improper',.03,.35,'action'))
    names=('direct_balanced','both_balanced','full_balanced','full_white','full_common','full_fast')
    for m in (2,3,4):
        for j,(law,q,noise,kind)in enumerate(cases):
            seed=2316221000+100*m+j
            rng=np.random.default_rng(seed)
            X=[];U=[];ref=[]
            for sl in parts(n,384):
                r=sl.stop-sl.start
                if law=='window':
                    u,x,y,info=model(r,m,rng,q,noise,law,1,kind,expose=True)
                    target0=reference(info,m,law)['uniform']
                else:
                    u,x,y=sample(r,m,rng,q,noise,law,1,kind)
                    target0=truth(u,q,m,1,law,kind)
                v=graph.evaluate(x,y,m)
                X.append(np.column_stack([v[k]for k in names]))
                U.append(u);ref.append(target0)
            z=np.concatenate(X);u=np.concatenate(U);base=np.concatenate(ref)
            for axis,w in [('mean',np.ones(n)),('slope',np.cos(np.pi*u)if kind=='action'else u)]:
                for t,k in enumerate(names):
                    d=(z[:,t]-base)*w
                    a=dict(m=m,law=law,q=q,noise=noise,kind=kind,key=k,axis=axis,n=n,seed=seed,
                         mean=np.mean(z[:,t]*w),target=np.mean(base*w),bias=d.mean(),se=d.std(ddof=1)/np.sqrt(n),
                         z=d.mean()/d.std(ddof=1)*np.sqrt(n),valid=int(law!='improper'))
                    rows.append(a)
            print('population',m,j,law,max(abs(r['z'])for r in rows if r['seed']==seed),flush=True)
    write('graph_population',rows)
    if max(abs(r['z'])for r in rows if r['valid'])>5.:
        raise ArithmeticError(max((r for r in rows if r['valid']),key=lambda r:abs(r['z'])))
if __name__=='__main__':identity();scaling();population()
