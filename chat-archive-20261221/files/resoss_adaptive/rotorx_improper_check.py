"""Verification with adversarial but stationary Gaussian contamination."""
from rotorx_improper_certificate import *
from rotorx_pair import gaussian

def explicit(x,y,m,center,mode='arbitrary',order=1):
    X=features(x,center[0]);Y=features(y,center[1])
    h=x.shape[1]
    out=np.zeros(len(x))
    for l,k,d,w in quartet(m,order,mode):
        for delay in (d,l-k-d):
            a,b=extent(l,k,delay,h)
            i=np.arange(a,b);j=i+delay
            out+=.5*w*np.mean(X[:,(i+l)*h+i]*Y[:,(j+k)*h+j].conj(),axis=1).real
    return out
def quartet_weights(p,m,mode='arbitrary',n=1):
    idx={tuple(row[:3]):j for j,row in enumerate(p['rows'])}
    u=np.zeros(len(idx))
    for l,k,d,w in quartet(m,n,mode):
        for delay in (d,l-k-d):
            u[idx[l,k,delay]]+=.5*w
    return u
def kernel(p,u,h):
    M=np.zeros((2*h-1,2*h-1))
    for z,(a,b)in zip(p['pseudo']@u,p['improper']):
        M[h-1+a,h-1+b]=z
    return (M+M.T)*.5
def adversary(K,memory):
    h=(len(K)+1)//2
    keep=np.abs(np.arange(1-h,h))<=memory
    a,T=np.linalg.eigh(K[np.ix_(keep,keep)])
    i=np.argmax(abs(a))
    r=np.zeros(len(K));r[keep]=T[:,i]
    return a[i],r
def banks(m,mode='arbitrary',n=1,h=H):
    panel=layout(m,h,mode,n)
    M=threshold(m,n,mode)
    proper=solve(panel,-1)[1]
    robust=solve(panel,M)[1]
    quartet0=quartet_weights(panel,m,mode,n)
    if robust is None or proper is None:raise ArithmeticError('feasibility')
    return panel,dict(proper=proper,robust=robust,explicit=quartet0)
def identities():
    rows=[];errors=[]
    for m in (2,3,4):
        for mode in ('point','arbitrary'):
            p,b=banks(m,mode)
            M=threshold(m,1,mode)
            rng=np.random.default_rng(2316820000+m)
            x=gaussian(rng,(19,H,4));y=gaussian(rng,(19,H,2));ref=.8,1.1
            X=features(x,ref[0]);Y=features(y,ref[1])
            for name,u in b.items():
                K=kernel(p,u,H)
                W=map_matrix(p,H,u)
                z=apply(X,Y,W)
                if name=='proper':direct=moments(x,y,m,mode,ref)
                elif name=='explicit':direct=explicit(x,y,m,ref,mode)
                else:direct=statistic(x,y,m,mode,ref,M)
                err=abs(z-direct).max()
                l,k,d,i,j=p['rows'].T
                for length in range(H):
                    peak,r=adversary(K,length)
                    direct=u@(r[H-1+l-d]*r[H-1-d-k])
                    err=max(err,abs(direct-peak))
                    rows.append(dict(m=m,mode=mode,key=name,memory=length,maximum=M,eigenvalue=peak,
                                     amplitude=abs(peak),reference_R=np.sum(u*u/p['df'])))
                    if name!='proper'and length<=M and abs(peak)>1.e-9:raise ArithmeticError('memory')
                if err>1.e-8:raise ArithmeticError(err)
                errors.append(dict(m=m,mode=mode,key=name,error=err))
    write('improper_adversary',rows);write('improper_check',errors)
def simulate(n,m,r,rng,sigma,c):
    # r is the finite impulse response of Y to complex-conjugated X noise.
    z=gaussian(rng,(n,3*H-2))
    x=z[:,H-1:2*H-1]
    y=np.lib.stride_tricks.sliding_window_view(z,H*2-1,axis=1).conj()@r
    f=gaussian(rng,(n,H,2))
    p=.035;w=.09
    a=rng.normal(size=(n,H));b=rng.normal(size=(n,H))
    beta=rng.uniform(-1.6,1.6,(n,1))
    xx=beta+a*np.sqrt(p)
    yy=m*beta+a*c/np.sqrt(p)+b*np.sqrt(w-c*c/p)
    def wave(x):return char(rng.uniform(-np.pi,np.pi,(n,1))+np.cumsum(x,1))
    target=np.exp(-m*p-w)*np.expm1(c)
    x=wave(xx)+sigma*(x+.25*f[:,:,0])
    y=wave(yy)+sigma*(y+.25*f[:,:,1])
    return x[...,None],y[...,None],target
def population(samples=32768):
    rows=[]
    sigma=1.
    for m in (2,3,4):
        panel,b=banks(m)
        M=threshold(m)
        mat={k:map_matrix(panel,H,u)for k,u in b.items()}
        K={k:kernel(panel,u,H)for k,u in b.items()}
        for j,(source,length)in enumerate((('proper',M),('robust',M+1))):
            peak,r=adversary(K[source],length)
            for sign in (-1,1):
                c=sign*.025
                seed=2316821000+100*m+10*j+sign
                rng=np.random.default_rng(seed)
                batch=[]
                for sl in parts(samples,512):
                    x,y,target=simulate(sl.stop-sl.start,m,r,rng,sigma,c)
                    X=features(x,sigma*sigma*1.0625);Y=features(y,sigma*sigma*1.0625)
                    batch.append({k:apply(X,Y,W)for k,W in mat.items()})
                z=mixed(batch)
                for key,d in z.items():
                    se=d.std(ddof=1)/np.sqrt(samples)
                    bias=sigma**4*(r@K[key]@r)
                    expected=target+bias
                    rows.append(dict(m=m,memory=length,maximum=M,adversary=source,key=key,sigma=sigma,
                             c=c,samples=samples,seed=seed,target=target,bias=bias,expected=expected,
                             observed=d.mean(),se=se,z=(d.mean()-expected)/se,z_signal=(d.mean()-target)/se))
        print(m,'max |z|',max(abs(v['z'])for v in rows),flush=True)
    write('improper_population',rows)
    if max(abs(v['z'])for v in rows)>5.:raise ArithmeticError('Gaussian contractions')
if __name__=='__main__':identities();population()
