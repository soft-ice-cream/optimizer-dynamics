"""Paired fixed-K short-time experiments. The independent unit is a block of records."""
from common import *
from period_core import S,draws
from period_shift import mask
from period_tangent_resonant_check import drift,velocity
from period_tangent_bound import resonant_speed
from period_flow_fast_bounded import parts
from counterexample_taper import shrink
import counterexample_window as win
def asymptote(d,m):
    n,K=d[7].shape[:2]
    z0=(d[0]-1j*d[1])/np.sqrt(2.)
    eta=d[9][...,0]+1j*d[9][...,1]
    x=z0+d[6]*eta.mean(1)
    D=d[2]*d[3]
    A=1j*d[5]*x
    shared=mask(d)
    b=velocity(x[:,None],drift(x[:,None],m,True),D[:,None],A[:,None],shared)[:,0]
    W=d[8].sum((1,3))/np.sqrt(K*S)
    W[shared,1]=0.
    B=(b*W).sum(-1)
    # Nominal displacement derivative, projected on the original two carriers.
    phi=2.*np.pi/S*np.arange(S)[None,:,None]*np.array([1.,m])[None,None,:]
    q=np.sqrt(2.)*(np.exp(1j*phi)*z0[:,None,:]).real
    g,r=win.saturated(q)
    f=np.stack([m*g[...,0]**(m-1)*g[...,1]*r[...,0],
                g[...,0]**m*r[...,1]],axis=-1)
    R=(1j*np.exp(-1j*phi)/np.sqrt(2.))*f
    v=R.mean(axis=1)
    carrier=np.exp(1j*phi[:,::2,:])
    loc=np.concatenate([np.zeros_like(R[:,:1]),R.cumsum(1)[:,:-1]],axis=1)/S
    base=loc[:,::2]
    cur=(2.*np.conj(carrier)*(carrier*base).real).mean(axis=1)
    delta=np.repeat(cur[:,None,:],K,axis=1)
    delta+=v[:,None]*np.arange(K)[None,:,None]
    # In cycle 0 the very first sample predates the initial half impulse.
    delta-=.5*R[:,0:1,:]/S
    delta[:,0]+=R[:,0].real/(S*(S//2))
    delta/=K
    F=(delta.conj()*eta/d[6][:,None]).real.sum((1,2))
    return F,B

def run(m,K,b,n,tau):
    seed=1852000000+100000*m+1000*K+b
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+400000).uniform(-.8,.8,n)
    A,B=asymptote(d,m)
    y,raw,F,W,peak=parts(d,m,t,tau)
    v=resonant_speed(d,m,y,tau)
    J=v*W
    old=F+J.sum((1,2))
    gamma=shrink(d,tau)
    tapered=F+(gamma*J).sum((1,2))
    ans={'pure':F,'old':old,'tapered':tapered,'path':raw}
    def avg(x):return float(np.mean(x))
    out=dict(m=m,K=K,b=b,n=n,seed=seed,tau=tau,F2=avg(A*A),B2=avg(B*B),
             relF=avg((F/tau-A)**2),relC=avg(((old-F)/np.sqrt(tau)-B)**2))
    if tau in (.72,.0072,.000072):
        # More expensive full observation approximation on a fixed random subset.
        small=tuple(a[:32] for a in d)
        y1,q,_=win.labels(small,m,t[:32],tau)
        np.testing.assert_allclose(y[:32],y1,atol=1.e-9,rtol=1.e-10)
        np.testing.assert_allclose(F[:32],q['force'],atol=1.e-8,rtol=1.e-8)
        out['full32']=avg(q['force_clock']**2)
        out['pure32']=avg(F[:32]**2)
    else:out['full32']=out['pure32']=''
    for tag,val in ans.items():out[tag]=avg(val**2)
    out['mispair']=avg((old-F)**2)
    return out

def main():
    rows=[]
    for m in [1,2,3]:
        for tau in [.72,.072,.0072,.00072,.000072,.0000072,.00000072]:
            a=[run(m,12,b,256,tau) for b in range(16)]
            rows+=a
            def avg(k):return np.mean([x[k] for x in a])
            print(m,tau,'F2/T² %.5g B2/T %.5g F0 %.5g B0 %.5g relErr %.3g %.3g old/F %.5g taper/F %.5g'%(
                avg('pure')/tau**2,avg('mispair')/tau,avg('F2'),avg('B2'),
                np.sqrt(avg('relF')/avg('F2')),np.sqrt(avg('relC')/avg('B2')),
                avg('old')/avg('pure'),avg('tapered')/avg('pure')),flush=True)
        save('counterexample_short',rows)
if __name__=='__main__':main()
