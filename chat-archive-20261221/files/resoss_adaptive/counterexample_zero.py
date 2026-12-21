"""Degenerate zero-amplitude counterexample.

At m=1, theta=0, x0=0 and common clocks, the unmodified linear force has
an exact conditional Gaussian upper bound on the actual Fisher information.
The bounded-force discrepancy is proved exponentially small in the report.
"""
from common import *
from period_core import S,quadrature,draws
from period_tangent_bound import generate
from counterexample_joint import labels
def case(n,K,seed):
    d=draws(n,K,1,seed,clock='shared')
    for k,v in enumerate([0.,0.,.45,.135,0.,1.,.1]):d[k][:]=v
    return d

def reference(data,tau):
    n,K=data[7].shape[:2]
    h=tau/(K*S)
    a=np.exp(-2.*data[3][:,0]*h)
    b=np.sqrt(data[2][:,0]*(1.-a*a))
    C=quadrature(1)[0]
    # One oscillator, derivative with respect to the linear restoring force.
    # Across two identical oscillators the derivative occupies the off-diagonal blocks.
    current=np.zeros((n,4,4))
    cross=np.zeros((n,4,4*K))
    full=np.zeros((n,4*K,4*K))
    for k in range(K):
        A=np.broadcast_to(np.eye(8)[:,:4],(n,8,4)).copy()
        Q=np.zeros((n,8,8))
        for j in range(S):
            angle=2.*np.pi/S+np.sqrt(h)*data[8][:,k,0,j]
            co=np.cos(angle);si=np.sin(angle)
            w=-a*h*(.5 if not k and not j else 1.)
            F=np.broadcast_to(np.eye(8),(n,8,8)).copy()
            F[:,0,0]=co;F[:,0,1]=a*si
            F[:,1,0]=-si;F[:,1,1]=a*co
            F[:,2:4,2:4]=F[:,:2,:2]
            F[:,2,0]=w*si;F[:,3,0]=w*co
            F[:,4:6,0]=C[:,j]
            F[:,6:8,2]=C[:,j]
            A=F@A;Q=F@Q@F.swapaxes(1,2)
            v=np.column_stack([si*b,co*b])
            Q[:,:2,:2]+=v[:,:,None]*v[:,None,:]
        P=A@current@A.swapaxes(1,2)+Q
        h0=A@cross
        s=slice(4*k,4*k+4)
        full[:,s,:]=h0[:,4:]
        full[:,:,s]=h0[:,4:].swapaxes(-1,-2)
        full[:,s,s]=P[:,4:,4:]
        current=P[:,:4,:4]
        cross=h0[:,:4].copy()
        cross[:,:,s]=P[:,:4,4:]
    iy=np.arange(4*K).reshape(K,4)[:,:2].ravel()
    iz=iy+2
    cov=full[:,iy][:,:,iy]+data[6][:,:1,None]**2*np.eye(2*K)
    W=full[:,iz][:,:,iy]
    V=full[:,iz][:,:,iz]
    I=np.linalg.solve(cov,W+W.swapaxes(-2,-1))
    N=np.linalg.solve(cov,W)
    Z=np.linalg.solve(cov,V)
    info=np.einsum('nij,nji->n',I,I)
    label=2.*(np.trace(Z,axis1=1,axis2=2)+np.einsum('nij,nji->n',N,N))
    return info,label

def trial(K,i):
    n=64
    tau=.1/K**2
    seed=1861000000+1000*K+i
    d=case(n,K,seed)
    y,L,peak=labels(d,1,0.,tau)
    yy,Lall=generate(d,1,0.,tau,mode='all')
    np.testing.assert_allclose(y,yy,rtol=1.e-10,atol=1.e-10)
    assert np.max(peak)<4.
    # Use 2 independent conditional covariance evaluations from each block.
    info,moment=reference(tuple(s[:2] for s in d),tau)
    def sq(x):return float(np.mean(x*x))
    return dict(K=K,tau=tau,i=i,n=n,seed=seed,conditional=float(info.mean()),
                gaussian=float(moment.mean()),thermal=sq(L['force']),joint=sq(L['force_clock']),
                all_source=sq(Lall),gap=sq(Lall-L['force_clock']))
def main():
    rows=[]
    for k in [8,16,32,64,128]:
        a=[trial(k,i) for i in range(24)]
        rows.extend(a)
        def avg(key):return np.mean([row[key] for row in a])
        info=avg('conditional')
        print(k,'variance / conditional Fisher',
              *['%.5g'%(avg(key)/info) for key in ('gaussian','thermal','joint','all_source')],
              'info term %.5g label term %.5g'%(info/(k*k*avg('tau')**4),avg('gaussian')/(k*avg('tau')**3)),
              flush=True)
        save('counterexample_zero',rows)
if __name__=='__main__':main()
