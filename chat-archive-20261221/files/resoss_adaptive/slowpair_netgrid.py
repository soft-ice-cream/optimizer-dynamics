"""Three-dimensional digitally shifted nets with the true prior draw as anchor.

Uniformity conditional on the *unordered orbit* follows from group invariance.
The t=0 net is built from the identity, reversal and upper Pascal matrices.
"""
from slowpair import *
from math import comb
@lru_cache(None)
def generators(m):
    if not 0<=m<=18:raise ValueError('Unsupported bit depth')
    N=2**m
    i=np.arange(N,dtype=np.int64)
    y=np.zeros((N,3),np.int64)
    y[:,0]=i
    for j in range(m):
        y[:,1]^=((i>>j)&1)<<(m-1-j)
        for k in range(j,m):
            if comb(k,j)%2:y[:,2]^=((i>>(m-1-k))&1)<<(m-1-j)
    return y
def shift(x,m):
    if x.shape[-1]!=3 or np.any(x>1.)or np.any(x<0.):raise ValueError('Invalid quantile')
    x=np.minimum(x,np.nextafter(1.,0.))
    q=x*(2**m)
    j=q.astype(np.int64)
    # Add (xor(index, generator)-index)/N, retaining all available low bits.
    return ((j[:,None,:]^generators(m)[None,:,:])+(q-j)[:,None,:])/(2**m)
def digital(D,nu,shared,m):
    q=np.column_stack([product_cdf(D),(nu[:,0]-.5)/1.25])
    y=shift(q,m)
    x=product_icdf(y[:,:,:2])
    x[:,0]=D
    a=(.5+1.25*y[:,:,2])**2
    a[:,0]=nu[:,0]**2
    flag=shared[:,None].astype(int)
    z=np.empty((len(D),2*x.shape[1],4))
    z[:,::2,:2]=x;z[:,::2,2]=a;z[:,::2,3]=flag
    z[:,1::2,:3]=z[:,::2,:3];z[:,1::2,3]=1-flag
    return z
def tetra(t,rng):
    w=sphere(t,rng)
    a,b=w[:,1],w[:,2]
    return np.column_stack([t,-t/3.+np.sqrt(8.)/3.*a,-t/3.+np.sqrt(2.)/3.*(-a+np.sqrt(3.)*b),
                      -t/3.+np.sqrt(2.)/3.*(-a-np.sqrt(3.)*b)])
def tetra_values(e,t,cand,scale):
    ll,h,j=e.transpose(2,0,1)
    def branch(sign):
        q=scale*sign*(cand-t[:,None])
        logp=ll[:,:,None]+(h[:,:,None]-.5*j[:,:,None]*q[:,None,:])*q[:,None,:]
        w=np.exp(logp-logp.max(axis=(1,2),keepdims=True)).sum(1)
        return sign*(w*cand).sum(1)/w.sum(1)
    return branch(1.),branch(-1.)
def check():
    rng=np.random.default_rng(3298000000)
    out=[]
    for m in range(12):
        n=2**m
        u=generators(m)
        for i in range(20):
            j,k=rng.integers(0,n,2)
            assert np.array_equal(u[j]^u[k],u[j^k])
        for a in range(m+1):
            for b in range(m+1-a):
                c=m-a-b
                index=((u[:,0]>>(m-a))<<(b+c))+((u[:,1]>>(m-b))<<c)+(u[:,2]>>(m-c))
                assert np.array_equal(np.sort(index),np.arange(n))
        d=rng.uniform(.18,.75,(12,2))*rng.uniform(.055,.22,(12,2))
        v=rng.uniform(.5,1.75,(12,1));q=rng.integers(2,size=12)
        g=digital(d,v,q,m)
        r=g[:,rng.integers(0,2*n)]
        z=digital(r[:,:2],np.sqrt(r[:,2:3]),r[:,3],m)
        p=rng.normal(size=4)
        err=abs(np.sort(g@p,axis=1)-np.sort(z@p,axis=1)).max()
        assert err<1.e-10
        t=rng.uniform(-1.,1.,128)
        w=tetra(t,rng)
        a=abs(w.mean(1)).max();b=abs((w*w).mean(1)-1./3.).max()
        assert max(a,b)<1.e-14 and abs(w).max()<=1.
        noise=rng.normal(size=(len(t),7,3));noise[:,:,2]=abs(noise[:,:,2])
        e,f=tetra_values(noise,t,w,.3)
        def prob(v):
            weight=np.exp(noise[:,:,0]+noise[:,:,1]*v-.5*noise[:,:,2]*v*v)
            return weight.sum(1)
        def ref(s):
            r=np.stack([prob(.3*s*(x-t)[:,None])for x in w.T],axis=1)
            return s*(w*r).sum(1)/r.sum(1)
        post=max(max(abs(ref(1)-e)),max(abs(ref(-1)-f)))
        assert post<1.e-12
        out.append(dict(bits=m,n=n,boxes=comb(m+2,2),orbit=err,first=a,second=b,posterior=post))
    print(len(out),max(x['orbit']for x in out),max(x['posterior']for x in out))
    save('slowpair_netgrid_check',out)
if __name__=='__main__':check()
