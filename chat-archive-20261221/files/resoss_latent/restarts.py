"""Compare future laws at exactly matched latent coordinates. No network."""
from system6 import *
SUBSETS={'actions':(), 'first':(1,), 'last':(5,), 'both':(1,5)}
def angle(z,j):
    t=phase(z,j)
    return t/np.maximum(1.e-15,np.abs(t))
def joint(z,S):
    a=[energy(z)]
    for j in S:
        v=angle(z,j)
        a.extend([v.real[:,None],v.imag[:,None]])
    return np.column_stack(a)
def flow(x,case,g,S):
    first=None
    for tick in range(3):
        x,_=evolve(x,case,g,S)
        if not tick:first=x
    return first,x
def paired(u,v,a,b,omega):
    # Terms u,v from noise stream one, a,b from an independent stream.
    f=(u-v)@omega.T
    h=(a-b)@omega.T
    mid=((u+v)-(a+b))@omega.T
    trig=4*np.sin(.5*f)*np.sin(.5*h)*np.cos(.5*mid)
    linear=((u-v)*(a-b)).sum(1)
    def ker(x,y):return np.exp(-.5*((x-y)**2).sum(1)/1.5**2)
    kernel=ker(u,a)+ker(v,b)-ker(u,b)-ker(v,a)
    return .5*linear.mean(),.5*trig.mean(),.5*kernel.mean()
def trial(case,r,S=32,n=96):
    rng=np.random.default_rng(seed(case,r,1))
    z=start(n,rng)
    v0=np.angle(z)
    v=rng.uniform(-np.pi,np.pi,v0.shape)
    xs=[z]
    for name,cols in SUBSETS.items():
        p=v.copy()
        for j in cols:p[:,j]=2.*v[:,0]+v0[:,j]-2.*v0[:,0]
        y=np.abs(z)*np.exp(1j*p)
        assert np.max(abs(energy(y)-energy(z)))<1.e-12
        for j in cols:assert np.max(abs(angle(y,j)-angle(z,j)))<1.e-12
        xs.append(y)
    x=np.stack(xs,axis=1)
    a=flow(x,case,np.random.default_rng(seed(case,r,1)+1),S)
    b=flow(x,case,np.random.default_rng(seed(case,r,1)+2),S)
    rows=[]
    for tau,one,two in zip([1,3],a,b):
        for i,(name,cols) in enumerate(SUBSETS.items(),1):
            line=dict(case=case,r=r,lag=tau,keep=name,S=S,n=n)
            for target,idx in [('I',()),('Z',cols)]:
                data=[joint(u[:,j],idx)for u in (one,two)for j in (0,i)]
                w=np.random.default_rng(1837).standard_normal((48,10))[:,:data[0].shape[1]]/1.5
                for k,p in zip(('mean','trig','rbf'),paired(*data,w)):
                    line[target+'_'+k]=p
            rows.append(line)
    return rows
def run(w,n,S):
    start_time=time.perf_counter()
    rows=[]
    for r in range(w,R,n):
        for case in CASES:rows+=trial(case,r,S)
    put(f'restart_{S}_part{w}',rows)
    print(w,S,len(rows),round(time.perf_counter()-start_time,3))
if __name__=='__main__':run(*map(int,sys.argv[1:]))
