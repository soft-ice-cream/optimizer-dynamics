"""Fixed old GRU, Jacobian Gram on all GRU parameters, and one fitted complex residual head."""
from bridge import *
from features import encode,complex_of
from scipy.special import expit
with np.load(SOURCE/'weights'/'control'/'affine_00256_00_plain.npz') as f:
    W={k:v.astype('d') for k,v in f.items() if k not in ('trace','grid')}
assert sum(x.size for x in W.values())==7044

def context(past,cache=False):
    f=encode(past,np.ones((len(past),4),complex))
    x=f['aligned'].astype(float);t=f['time'].astype(float)
    h=np.zeros((len(x),32))
    def gru(k):return W['encoder.'+k+'_l0']
    a,b=gru('weight_ih'),gru('weight_hh')
    steps=[]
    for j in range(x.shape[1]):
        u=x[:,j]@a.T+gru('bias_ih');v=h@b.T+gru('bias_hh')
        r,z=np.split(expit(u[:,:64]+v[:,:64]),2,1)
        n=np.tanh(u[:,64:]+r*v[:,64:])
        if cache:steps.append((x[:,j],h,r,z,n,v[:,64:]))
        h=(1-z)*n+z*h
    y=np.concatenate((np.repeat(h[:,None],4,axis=1),t),-1)
    layers=[]
    for k in [0,2,4]:
        u=W[f'head.body.{k}.weight']
        pre=y@u.T+W[f'head.body.{k}.bias']
        if cache:layers.append((y,u,pre))
        y=pre if k==4 else pre*expit(pre)
    y=y.reshape(len(h),4,2,2)
    y=y/np.sqrt(1.+(y*y).sum(-1,keepdims=True))
    d,g=complex_of(y).transpose(2,0,1)
    features=np.concatenate([layers[-1][0] if cache else hidden(h,t),np.ones((len(h),4,1))],-1)
    anchor=unit(past[:,-1].astype(complex))
    A=anchor[:,0]**2;B=anchor[:,1]
    align=np.stack([A.conj(),B.conj(),A*B.conj()],-1)[:,None]
    return d,g,features,align,(steps,layers,b)
def hidden(h,t):
    y=np.concatenate((np.repeat(h[:,None],4,axis=1),t),-1)
    for k in [0,2]:
        pre=y@W[f'head.body.{k}.weight'].T+W[f'head.body.{k}.bias']
        y=pre*expit(pre)
    return y
def flat(m):return np.stack([m.real,m.imag],axis=-1).reshape(*m.shape[:-2],-1)
def grad_map(d,g):
    # The 24 columns of the joint three-moment perturbation in the real two-component representation.
    eye=np.eye(24).reshape(24,4,3,2)
    A,B,C=complex_of(eye).transpose(2,0,1)
    return flat(np.stack([g[:,None]*A-B,d[:,None]*A.conj()-C],axis=-1))*(2./4)
def gram(d,g,tape):
    """Exact Gram of gradient changes, including cross-time terms for every tied weight."""
    steps,layers,b=tape
    n=len(d)
    m=grad_map(d,g).reshape(n,24,4,2,2)
    y=layers[-1][2].reshape(n,1,4,2,2)
    q=1+(y*y).sum(-1,keepdims=True)
    v=((m-y*(y*m).sum(-1,keepdims=True)/q)/np.sqrt(q)).reshape(n,24,4,4)
    J=[]
    for i,(x,w,pre) in enumerate(reversed(layers)):
        if i:
            p=expit(pre)
            v*= (p*(1.+(1.-p)*pre))[:,None]
        J.append((v.swapaxes(-1,-2)@x[:,None]).reshape(n,24,-1))
        J.append(v.sum(2))
        v=v@w
    v=v[:,:,:,:32].sum(2)
    ins=[];rec=[]
    for x,h,r,z,u,wh in reversed(steps):
        an=(1-z)*(1-u**2)
        ar=an*wh*r*(1-r)
        az=(h-u)*z*(1-z)
        dr=v*ar[:,None];dz=v*az[:,None];dn=v*an[:,None]
        ins.append(np.concatenate([dr,dz,dn],-1))
        rec.append(np.concatenate([dr,dz,dn*r[:,None]],-1))
        v=v*z[:,None]+rec[-1]@b
    for j,seq in enumerate((ins,rec)):
        vecs=np.stack(seq,axis=-2)
        xx=np.stack([step[j] for step in reversed(steps)],axis=1)
        J.append((vecs.swapaxes(-1,-2)@xx[:,None]).reshape(n,24,-1))
        J.append(vecs.sum(2))
    J=np.concatenate(J,axis=-1)
    assert J.shape==(n,24,7044)
    return J@J.swapaxes(1,2)
def design(n,seed,stress=False,test=False):
    p=gen.setup(n,seed,stress)
    z=gen.simulate(p,seed+1,frames=20 if test else 12)
    g=np.random.default_rng(seed+2)
    obs=z+p['sigma'][:,None]*(g.normal(size=z.shape)+1j*g.normal(size=z.shape))
    d,k,x,anchor,tape=context(obs[:,:12],cache=not test)
    if not test:return expose(p,z[:,11]),d,k,x,anchor,tape
    A,B,C=(labels(obs[:,11+np.array(GRID)])*anchor).transpose(2,0,1)
    x=np.concatenate([x,A[...,None]*x],axis=2).reshape(-1,66)
    base=(d+k*A-B).ravel()
    H=x.conj().T@x/len(x)
    c=x.conj().T@base/len(x)
    return H,c,(abs(base)**2).mean()
def fit_map(features):
    x=features.reshape(-1,features.shape[-1])
    return -.5*np.linalg.solve(x.T@x+len(x)*.002*np.eye(x.shape[1]),x.T)
def fit(M,d,g,L):
    A,B,C=M.transpose(3,1,0,2)
    a=(d+g*A-B).reshape(len(A),-1)
    b=(g+d*A.conj()-C).reshape(len(A),-1)
    return np.concatenate([a@L.T,b@L.T],axis=-1)
def score(w,test):
    H,c,b=test
    def norm(x):return np.sum((x@H.T)*x.conj(),axis=-1).real
    risk=b+2*(w.conj()@c).real+norm(w)
    var=norm(w-w.mean(0)).sum()/(len(w)-1)
    fixed=b+2*(w.mean(0).conj()@c).real+norm(w.mean(0))
    assert abs(risk.mean()-fixed-var*(1-1/len(w)))<1.e-10
    return risk,var,b
