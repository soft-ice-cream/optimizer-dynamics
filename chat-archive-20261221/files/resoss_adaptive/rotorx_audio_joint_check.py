"""Independent torus, variance, posterior and finite-sample checks."""
from rotorx_audio_joint import *
def exact(raw,L,turns=4):
    dims=len(raw)
    choices=np.indices((2*turns+1,)*dims).reshape(dims,-1).T-turns
    z=np.linalg.solve(L[:-1,:-1],(raw+TAU*choices).T).T
    return softmax(-.5*np.sum(z*z,axis=1))@char(z@L[-1,:-1])*np.exp(-.5*L[-1,-1]**2)
def check():
    rng=np.random.default_rng(2311000101)
    rows=[]
    for k in (2,3,12):
        N=64
        for m in (2,3,4):
            hist=char(rng.uniform(-np.pi,np.pi,size=(N,k,2)))*rng.lognormal(size=(N,k,2))
            ref=char(rng.uniform(-np.pi,np.pi,size=(N,4)))*rng.lognormal(size=(N,4))
            ref[0]=0.
            offsets=rng.normal(size=(N,2));speed=rng.normal(size=(N,1))
            times=np.arange(k)
            y=char(offsets[:,None,:]+speed[:,:,None]*times[None,:,None]*np.array([1,m]))
            rot=char(offsets[:,[0]]+speed*(k-1+np.asarray(HORIZONS)))
            yrot=char(offsets[:,[1]]+m*speed*(k-1+np.asarray(HORIZONS)))
            data=angular_data(hist,ref,m)
            altered=angular_data(hist*y,ref*rot,m)
            other=ref.copy();other[:,1:]=1.j
            for c in (1.,0.,-1.):
                design=(.008,.05,.015,.01)
                result=solve(data,m,design,c=c,diagnostics=True)
                pred=solve(altered,m,design,c=c,diagnostics=True)
                e=max(np.max(abs(yrot*result[t]-pred[t]))for t in ('value','principal'))
                leak=np.max(abs(result['value'][:,0]-solve(angular_data(hist,other,m),m,design,c=c)['value'][:,0]))
                if max(e,leak)>1.e-7:raise ArithmeticError((e,leak))
                sx,sy,tx,ty=data[3:]
                raw=np.column_stack([data[0],data[1][:,0]])
                v,q,d,s=design
                L=history_factor(k,m,1,q,d,s,c,'brown',v,sx,sy,tx[:,0],ty[:,0])
                M,times=maps(k,m,1)
                B=np.minimum(times[:,None],times[None,:])
                direct=np.block([[q*B,m*c*q*B],[m*c*q*B,(m*m*q+d)*B+s*np.outer(times,times)]])
                sensor0=v*np.column_stack([sx,tx[:,0],sy,ty])
                direct=M@(direct+np.eye(len(direct))*sensor0[:,:,None])@M.T
                cov_err=np.max(abs(direct-L@L.transpose(0,2,1)))
                extra=history_factor(k,m,1,q,d,s,c,'action',v,sx,sy,tx[:,0],ty[:,0])
                # Rebuild variable-action noise by summing the coefficients
                # of each past physical-time increment independently.
                Bx=np.column_stack([sx,tx[:,0]])
                By=np.column_stack([sy,ty])
                K=np.tril(np.ones_like(B),-1)[:,:-1]
                def ct(z):
                    w=.1*d*(z[:,1:]+z[:,:-1])
                    return (K*w[:,None,:])@K.T
                add=np.zeros((N,len(B)*2,len(B)*2))
                add[:,:len(B),:len(B)]=ct(Bx)
                add[:,len(B):,len(B):]=ct(By)-d*B
                cov_err=max(cov_err,np.max(abs(direct+M@add@M.T-extra@extra.transpose(0,2,1))))
                if cov_err>1.e-8:raise ArithmeticError(cov_err)
                if k<4:
                    ans=np.array([exact(r,l)for r,l in zip(raw,L)])*data[2][:,0]
                    err=abs(ans-result['value'][:,0])
                    violation=np.max(err-result['error'][:,0])
                    if violation>1.e-7:raise ArithmeticError((k,m,c,violation))
                else:err=violation=None
                rows.append(dict(k=k,m=m,c=c,equivariance=e,leak=leak,covariance=cov_err,
                        posterior=err.max()if err is not None else '',violation=violation))
    write('audio_joint_check',rows)
    print('checks',max(r['equivariance']for r in rows),
          max(r['covariance']for r in rows),max(r['violation']or 0. for r in rows),flush=True)
def settings():
    return [(.0005,.05,.015,.01),(.008,.0005,0.,0.),(.008,.05,.015,.01),(.008,.75,.015,.01),
            (.072,.05,.015,.01),(.072,.75,.25,.01)]
def verify():
    rows=[]
    for k in (3,12):
        for m in (2,3,4):
            for h in HORIZONS:
                for j,(v,q,d,s)in enumerate(settings()):
                    for g in (0.,1.):
                        for coeff in (.01,.1,1.):
                            sx=np.full((1,k+1),g*v);sy=np.full_like(sx,v)
                            C=coeff*covariance(k,m,h,sx,sy,q,d,s)
                            vB,vAB,p,excess=performance(C)
                            a=[x[0]for x in (vB,vAB,p,excess)]
                            if vB[0]+1.e-8<vAB[0]or (g==0. and vB[0]-vAB[0]>1.e-8):raise ArithmeticError
                            rows.append(dict(k=k,m=m,h=h,config=j,x_scale=g,scale=coeff,
                                        vB=a[0],vAB=a[1],tail=a[2],excess=a[3]))
    write('audio_joint_gap',rows)
    print('strict',sum(r['excess']>1.e-8 for r in rows),len(rows),flush=True)
def draw(k,m,h,params,n,rng):
    """Sample independent raw Gaussian noises with random initial angles and speed."""
    v,q,d,s=params
    t=np.r_[np.arange(k),k-1+h]
    inc=np.sqrt(np.diff(t,prepend=0))
    def path(variance):return np.cumsum(inc*rng.normal(size=(n,k+1)),axis=1)*np.sqrt(variance)
    common=path(q)
    slow=path(d)+rng.normal(size=(n,1))*np.sqrt(s)*t
    fast=rng.uniform(-np.pi,np.pi,size=(n,1))*t+common
    x=rng.uniform(-np.pi,np.pi,size=(n,1))+fast+rng.normal(size=fast.shape)*np.sqrt(v)
    y=rng.uniform(-np.pi,np.pi,size=(n,1))+slow+m*fast+rng.normal(size=fast.shape)*np.sqrt(v)
    r=np.column_stack([x,y])@maps(k,m,h)[0].T
    return char(np.stack([x[:,:-1],y[:,:-1]],axis=2)),char(x[:,[-1]]),char(y[:,-1]),r
def synthetic(n=16384):
    rows=[];k=12
    for m,h in ((2,1),(2,4),(4,1),(4,8)):
        for j,params in enumerate(settings()):
            seed=2311000200+m*100+h*10+j
            rng=np.random.default_rng(seed)
            v,q,d,s=params
            H0,r,y,z=draw(k,m,h,params,n,rng)
            g=(h,)
            obs=angular_data(H0,r,m,g)
            x=np.full((1,k+1),v)
            C=covariance(k,m,h,x,x,q,d,s)
            vB,vAB,tail,excess=performance(C)
            idx=np.arange(0,C.shape[1]-2,2)
            reg=np.linalg.solve(C[0][idx][:,idx],C[0,-1,idx])
            oracle=obs[2][:,0]*np.exp(-.5*vB[0])*char(z[:,idx]@reg)
            assert abs(obs[2][:,0]*char(z[:,-1])-y).max()<1.e-9
            values=dict(oracle_b=oracle)
            for part in parts(n,1024):
                data=tuple(a[part]for a in obs)
                joint=solve(data,m,params,gaps=g,diagnostics=True)
                a,b=relative_for_part(H0[part],r[part],m,v,d,s,g)
                v0=dict(joint=joint['value'][:,0],principal=joint['principal'][:,0],relative=a,linear=b,
                    separate=solve(data,m,params,c=0.,gaps=g)['value'][:,0])
                for name,p in v0.items():
                    if name not in values:values[name]=np.empty(n,complex)
                    values[name][part]=p
            loss=abs(values['joint']-y)**2
            for name,a in values.items():
                e=abs(a-y)**2
                rows.append(dict(m=m,h=h,j=j,seed=seed,n=n,key=name,risk=e.mean(),
                 gap=(e-loss).mean(),se=(e-loss).std(ddof=1)/np.sqrt(n),
                 oracleB=1.-np.exp(-vB[0]),oracleAB=1.-np.exp(-vAB[0]),tail=tail[0],guarantee=excess[0]))
            print(m,h,j,'risk',round(loss.mean(),6),'oracle B',round(1.-np.exp(-vB[0]),6),flush=True)
    write('audio_joint_simulation',rows)
def relative_for_part(H0,r,m,v,d,s,g):
    x,y=H0.transpose(2,0,1)
    angle=y*x.conj()**m
    ref=r**m
    R=np.full(angle.shape,v*(m*m+1.))
    Rf=np.full(ref.shape,v*(m*m+1.))
    return posterior(angle,ref,R,Rf,d,s,gaps=g)[0][:,0],best_linear(angle,ref,R,Rf,d,s,g)[:,0]
if __name__=='__main__':
    check();verify()
    if 'verify'not in sys.argv:synthetic()
