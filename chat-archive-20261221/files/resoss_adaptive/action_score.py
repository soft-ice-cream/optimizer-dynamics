"""Single-channel local responses from the uncoupled OU law. No paired recordings."""
from common import *
from exchange import SLOPE,CLOCK
T=np.arange(12,dtype=float)
def samples(n,seed,eps,stress=False,signal=True):
    """Conditional law in the per-mode rotating frame. All inputs are measured |z|^2."""
    g=np.random.default_rng(seed)
    I=g.uniform(.45,1.85,n)
    gamma=g.uniform(.055,.22,n)
    bath=g.uniform(.18,.75,n)*(1.4 if stress else 1.)
    sigma=g.uniform(.018,.16,n)
    r=g.normal(size=(n,12,2))
    a=np.exp(-eps*gamma[:,None]*T)
    mu=a*np.sqrt(I[:,None])
    C=(bath[:,None,None]/2)*(np.exp(-eps*gamma[:,None,None]*abs(T[:,None]-T))-a[:,:,None]*a[:,None,:])
    C+=np.eye(12)*(sigma**2)[:,None,None]
    L=np.linalg.cholesky(C)
    e=L@r
    x=(mu+e[:,:,0])**2+e[:,:,1]**2
    if not signal:return x
    u=a/(2*np.sqrt(I[:,None]))
    t=np.stack([u*T,u*T**2,u*CLOCK],2)
    W=np.linalg.solve(L,t)
    z=np.einsum('nij,ni->nj',W,r[:,:,0])
    U,D,O=z.T
    V=U**2-(W[:,:,0]**2).sum(1)-D/(2*I)
    return x,responses(I,U,D,V,O)
def responses(I,U,D,V,O):
    # M0=1 is known. H_p is p L_{p-1} + V_p.
    q={f'L{j}':I**j*D for j in range(4)}
    for j in (1,2,3):
        q.update({f'M{j}':I**j,f'U{j}':I**j*U,f'H{j}':I**j*V+j*q[f'L{j-1}'],f'O{j}':I**j*O})
    return q
def data(n,seed,eps,stress=False):
    assert n%2048==0
    z=[samples(2048,seed+100*i,eps,stress) for i in range(n//2048)]
    return np.concatenate([a for a,_ in z]),{k:np.concatenate([b[k] for _,b in z]) for k in z[0][1]}
def basis(x):
    d=np.diff(x)
    y=x-x.mean(1,keepdims=True)
    w=np.sqrt(.0025+np.mean(d*d,axis=1))
    a=y/w[:,None]
    p=a@CLOCK/np.linalg.norm(CLOCK)
    c=CLOCK**2-(CLOCK**2).mean()
    b=a@c/np.linalg.norm(c)
    log=np.log(w)
    v=np.mean(x,axis=1)
    return np.column_stack([x,a,p,p*p,b,b*b,log,v,x[:,0]-v,x[:,-1]-v,1/w,1/(w*w),
        (a*a).mean(1),(d[:,:-1]*d[:,1:]).mean(1)/(w*w),v*p,v/w,v*p/w,v*p*p/w])
def init(d,h,k,g):
    return [g.normal(scale=d**-.5,size=(d,h)),np.zeros(h),g.normal(scale=h**-.5,size=(h,h)),
          np.zeros(h),g.normal(scale=.1*h**-.5,size=(h,k)),np.zeros(k)]
def forward(x,w):
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    return b@w[4]+w[5],a,b
def backward(x,y,w):
    q,a,b=forward(x,w)
    v=(q-y)/len(q)
    j=(v@w[4].T)*(1.-b*b)
    k=(j@w[2].T)*(1.-a*a)
    return [x.T@k,k.sum(0),a.T@j,j.sum(0),b.T@v,v.sum(0)]
def fit(x,y,seed,h=48,steps=1800,batch=512,lr=.003):
    g=np.random.default_rng(seed)
    labels=list(y.keys())
    a=basis(x);b=np.column_stack(list(y.values()))
    mx,sx,my,sy=a.mean(0),a.std(0)+1.e-9,b.mean(0),b.std(0)+1.e-9
    a=(a-mx)/sx;b=(b-my)/sy
    w=init(a.shape[1],h,b.shape[1],g)
    r=[np.zeros_like(p) for p in w];v=[p.copy() for p in r]
    for j in range(steps):
        ix=g.integers(0,len(a),size=batch)
        gs=backward(a[ix],b[ix],w)
        step=lr*(.03+.485*(1+np.cos(np.pi*j/steps)))
        for i,t in enumerate(gs):
            v[i]=.9*v[i]+.1*t
            r[i]=.999*r[i]+.001*t*t
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(r[i]/(1-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(p).all() for p in w)
    return dict(w=w,mx=mx,sx=sx,my=my,sy=sy,keys=labels)
def predict(x,model):
    a=(basis(x)-model['mx'])/model['sx']
    b=forward(a,model['w'])[0]*model['sy']+model['my']
    return dict(zip(model['keys'],b.T))
def pair(a,b,m=2,n=1):
    """Low-rank witness. Only z_i(x) * w_i(y) enter, center on the test batch separately."""
    def term(k,i,j):
        # k sign is assigned to the first mode
        return np.column_stack([k*a[i],b[j]])
    cross=term(-m*n,f'U{m}',f'U{n}')
    odd=term(-m*n,f'O{m}',f'O{n}')
    h=[term(.5*m*m,f'H{m}',f'M{n}'),term(.5*n*n,f'M{m}',f'H{n}')]
    if n>1:h.append(term(-.5*m*n*n,f'L{m}',f'M{n-1}'))
    if m>1:h.append(term(-.5*m*m*n,f'M{m-1}',f'L{n}'))
    return dict(odd=odd,cross=cross,whole=np.stack([cross]+h,axis=1),
               var=np.stack(h,axis=1),first=np.stack([cross]+h[:2],axis=1))
def features(X,model,m=2,n=1):
    return pair(*[predict(z,model) for z in X.transpose(2,0,1)],m,n)
def save_model(name,model):
    q={k:v for k,v in model.items() if k!='w'}
    q.update({f'w{i}':v for i,v in enumerate(model['w'])})
    np.savez_compressed(ROOT/(name+'.npz'),**q)
def read_model(name):
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as f:
        d=dict(f)
    d['w']=[d.pop('w'+str(i)) for i in range(6)]
    d['keys']=d['keys'].tolist()
    return d
def check():
    g=np.random.default_rng(65250000)
    x=g.normal(size=(512,23));y=g.normal(size=(512,11))
    w=init(23,8,11,g)
    gs=backward(x,y,w)
    errs=[]
    for _ in range(8):
        d=[g.normal(size=a.shape)*.5 for a in w]
        def loss(t):
            a=[u+t*v for u,v in zip(w,d)]
            return ((forward(x,a)[0]-y)**2).sum()/(2*len(x))
        errs.append(abs((loss(1.e-6)-loss(-1.e-6))/2.e-6-sum((u*v).sum() for u,v in zip(gs,d))))
    assert max(errs)<1.e-7
    results=[]
    for eps in (0.,.006,.06):
        a,b=data(65536,65300000+int(eps*1.e6),eps)
        h=fit(a[:1000],{k:q[:1000] for k,q in b.items()},65250001,steps=5)
        save_model('score_check_model',h)
        v=read_model('score_check_model')
        z=predict(a[:46],v)
        assert all(np.allclose(j,z[k]) for k,j in predict(a[:46],h).items())
        for k in b:
            if k.startswith('M'):continue
            t=b[k]
            results.append(dict(eps=eps,key=k,mean=t.mean(),sd=t.std(),z=t.mean()/t.std()*len(t)**.5))
    assert max(abs(x['z']) for x in results)<5.
    save('score_moments',results)
    record('score_check',dict(derivative=max(errs),max_z=max(abs(x['z']) for x in results)))
    print(read('score_check'))
if __name__=='__main__':check()
