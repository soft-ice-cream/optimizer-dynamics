"""Independent tests of the K*tau crossover against the frozen, exact finite-K Gaussian score."""
from common import *
from period_core import S,draws
from period_tangent_bound import resonant_speed,generate
from period_shift import mask
from period_flow_fast_bounded import parts
from counterexample_taper import shrink
from counterexample_joint import geometry,coefficients

def reference(data,m,tau,y):
    R,A,D,C,sig,both=geometry(data,m)
    n,K=y.shape[:2]
    e=tau/K
    L=np.linalg.eigh(C/np.einsum('ni,nj->nij',sig,sig))
    lam,U=L
    V=U/sig[:,:,None]
    d=np.arccosh(1.+.5*e*lam)[:,None,:]
    r=np.arange(K)[None,:,None]
    # For the tested grid the arguments remain safely below overflow.
    x=(r+.5)*d;u=(K+.5)*d
    alpha=1.-np.exp(x-u)*(1.+np.exp(-2.*x))/(1.+np.exp(-2.*u))
    b=np.einsum('nji,nj->ni',V,R)/lam
    g=np.einsum('nki,nji->nkj',alpha*b[:,None,:],V)
    w=g.copy()
    w[:,:-1]-=g[:,1:]
    # Check both the cost and the exact discrete normal equations.
    delta=w*sig[:,None,:]**2
    delta[:,1:]-=delta[:,:-1].copy()
    residual=delta/e+g@C-R[:,None,:]
    assert np.max(abs(residual))<1.e-6,np.max(abs(residual))
    a=np.einsum('nki,nij->nkj',g,A)
    phase=2.*np.pi/S*np.arange(S)[None,:]*np.array([1.,m])[:,None]
    car=-1j*np.sqrt(2./S)*np.exp(-1j*phase)
    noise=np.einsum('nkij,ij->nki',data[7],car)
    zeta=np.stack([noise.real,noise.imag],axis=-1).reshape(n,K,4)
    W=data[8].sum(-1)/np.sqrt(S)
    W[both,:,1]=0.
    Z=g*np.sqrt(D[:,None,:])
    eta=data[9].reshape(n,K,4)
    L=np.sqrt(e)*((Z*zeta).sum((1,2))+(a*W).sum((1,2)))+(w*sig[:,None,:]*eta).sum((1,2))
    x0=(data[0]-1j*data[1])/np.sqrt(2.)
    yy=y-x0[:,None,:]
    observable=(w*np.stack([yy.real,yy.imag],-1).reshape(n,K,4)).sum((1,2))
    info=e*(g*R[:,None,:]).sum((1,2))
    energy=e*((Z**2).sum((1,2))+(a**2).sum((1,2)))+((w*sig[:,None,:])**2).sum((1,2))
    np.testing.assert_allclose(info,energy,atol=1.e-11,rtol=1.e-7)
    beta=np.einsum('nij,ni->nj',A,np.linalg.solve(C,R[...,None])[...,0])
    gap=e*((a-beta[:,None,:])**2).sum((1,2))
    return L,observable,info,gap

def trial(m,K,index,b,n):
    c=[.001,.01,.1][index];tau=c/K
    seed=1856000000+1000000*m+1000*K+100*index+b
    if b>=50:raise ValueError('reserve distinct seeds')
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+50).uniform(-.8,.8,n)
    y,raw,heat,coef,peak=parts(d,m,t,tau)
    v=resonant_speed(d,m,y,tau)
    L=heat+(v*coef).sum((1,2))
    scalar=heat+(shrink(d,tau)*v*coef).sum((1,2))
    g=coefficients(d,m,y,tau)
    joint=heat+(g*coef).sum((1,2))
    oracle,proxy,info,gap=reference(d,m,tau,y)
    def sq(x):return float((x*x).mean())
    row=dict(m=m,K=K,b=b,n=n,c=c,tau=tau,seed=seed,info=float(info.mean()),G=float(gap.mean()),
             slow=sq(oracle),observed=sq(proxy-oracle),exceeds=int((peak>4.).sum()))
    for key,a in [('old',L),('thermal',heat),('scalar',scalar),('joint',joint)]:
        row[key+'_moment']=sq(a)
        row[key+'_error']=sq(a-oracle)
        row[key+'_visible']=sq(a-proxy)
    if m==3 and b<8:
        y1,allctrl=generate(d,m,t,tau,mode='all')
        np.testing.assert_allclose(y,y1,rtol=1.e-10,atol=1.e-10)
        row['all_error']=sq(allctrl-oracle)
        row['all_delta']=sq(allctrl-joint)
    else:row['all_error']=row['all_delta']=''
    return row

def main():
    rows=[]
    for m in [3,1,2]:
        for K in [12,48,192,768]:
            for index in [0,1,2]:
                g=[trial(m,K,index,b,32) for b in range(32)]
                rows.extend(g)
                def avg(k):return np.mean([r[k] for r in g if r[k]!=''])
                print(m,K,g[0]['c'],'obs old heat scalar joint normalized rms',
                      *['%.5g'%np.sqrt(avg(k)/avg('info')) for k in ['observed','old_error','thermal_error',
                                                  'scalar_error','joint_error']],
                      'ratio %.4f'% (avg('old_moment')/avg('joint_moment')),flush=True)
                save('counterexample_crossover',rows)
if __name__=='__main__':main()
