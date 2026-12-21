"""Independent double-precision matrices and brute-force minibatch enumeration."""
from forecast import *
import itertools
def forward(H,h,v,d,b,T,mode):
    n,p=h.shape;g=h.mean(0);L=H.mean(0);ds=np.diag(d);I=np.eye(p)
    assert np.allclose(L,np.diag(np.diag(L)))
    D=H-L
    A=np.block([[I-ds@L,MOM*I],[-ds@L,MOM*I]])
    C=np.vstack((ds,ds))
    m=np.r_[g*0,v]
    cov=np.zeros((p*2,p*2))
    for _ in range(T):
        U=h-g
        W=D@m[:p]
        f=U+W
        Q=f.T@f/(n*b)
        if mode=='det':Q*=0
        if mode=='add':Q=U.T@U/(n*b)
        if mode=='indep':Q=(U.T@U+W.T@W)/(n*b)
        if mode in ('full','energy','indep'):
            Q+=(D@cov[:p,:p]@D).mean(0)/b
        cov=A@cov@A.T+C@Q@C.T
        if mode=='energy':cov*=np.tile(I,(2,2))
        m=A@m-C@g
    return g@m[:p]+.5*(m[:p]@L@m[:p]+np.trace(L@cov[:p,:p]))
def enumerate_paths(H,h,v,d,b,T):
    ix=np.array(list(itertools.product(range(len(h)),repeat=b)))
    J=H[ix].mean(1);K=h[ix].mean(1)
    x=np.zeros((1,len(v)));s=v[None,:]
    for i in range(T):
        f=K[:,None,:]+np.einsum('nij,kj->nki',J,x)
        ds=MOM*s[None]-f*d
        x=(x[None]+ds).reshape(-1,len(v))
        s=ds.reshape(x.shape)
    return np.mean(x@h.mean(0)+.5*((x@H.mean(0))*x).sum(1))
def check():
    rng=np.random.default_rng(873654)
    err=[];br=[];feedback=[]
    for rep in range(10):
        q=rng.normal(size=(3,2,5))*.55
        _,W=np.linalg.eigh((q.transpose(0,2,1)@q).mean(0))
        q=q@W
        H=q.transpose(0,2,1)@q
        l=np.diag(H.mean(0)).copy()
        v=rng.normal(size=5)*.11
        h=rng.normal(size=(3,5))+.45*H[:,:,2]
        d=rng.uniform(.01,.4,size=5)
        model=Problem(l,q,h,v,torch.float64,'cpu',b=2)
        for T0 in (1,2,3,4,8):
            val=model.estimate(d,T0)
            exact=np.array([forward(H,h,v,d,2,T0,name)for name in NAMES])
            err.extend(abs(val-exact))
            if T0<=4:br.append(abs(enumerate_paths(H,h,v,d,2,T0)-val[-1]))
            assert val[-1]>=val[2]-1.e-11
            if T0==1:assert np.ptp(val[1:])<1.e-11
            if T0==2:feedback.append(val[-1]-val[2])
    print('forward evaluations',len(err),max(err),'enumerated',len(br),max(br),'min feedback t=2',min(feedback))
    assert max(err+br)<1.e-10
if __name__=='__main__':check()
