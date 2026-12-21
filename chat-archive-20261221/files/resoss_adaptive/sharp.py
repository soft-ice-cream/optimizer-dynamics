"""Independent second-order stroboscopic jets and two nonzero coefficients in the risk-order proof.
Uses the deterministic zero-slow-time limit, holding the integrated kick amplitude distinct."""
from common import *
from bridge import F,jets
def polynomial(z,frames=20,steps=32):
    # Real q,p, coefficients of 1, tau, tau^2, with tau the integrated signed kick.
    q=np.zeros(z.shape+(3,));p=np.zeros_like(q)
    q[...,0]=np.sqrt(2)*z.real
    p[...,0]=-np.sqrt(2)*z.imag
    phi=np.pi*2/steps*np.array([[1.],[2.]])
    c=np.cos(phi);s=np.sin(phi)
    out=[(q-1j*p)/np.sqrt(2)]
    def kick():
        x=q[:,0];y=q[:,1]
        p[:,0,1]-=x[:,0]*y[:,0]/steps
        p[:,0,2]-=(x[:,0]*y[:,1]+x[:,1]*y[:,0])/steps
        p[:,1,1]-=.5*x[:,0]**2/steps
        p[:,1,2]-=x[:,0]*x[:,1]/steps
    for i in range(frames-1):
        for k in range(steps):
            kick()
            q,p=q*c+p*s,p*c-q*s
            kick()
        out.append((q-1j*p)/np.sqrt(2))
    return np.stack(out,1)
def curvature():
    p=levels.setup(96,42500000)
    z=levels.init(p)
    a,b=z.T
    q=polynomial(z)
    N=1j/np.sqrt(2)*np.stack([a.conj()*b,.5*a*a],1)
    acc=-abs(a)**2*b*.5
    e0=abs(q[:,:,:,0]-z[:,None]).max()
    e1=abs(q[:,:,:,1]-np.arange(q.shape[1])[None,:,None]*N[:,None]).max()
    e2=abs(np.diff(q[:,:,1,2],n=2,axis=1)-acc[:,None]).max()
    assert e0<1.e-10 and e1<1.e-9 and e2<1.e-9
    return dict(zero_order=e0,first_variation=e1,second_difference=e2)
def probe():
    M=24
    a,b=np.meshgrid(np.arange(M),np.arange(M),indexing='ij')
    r1=1.12;r2=.93
    z=np.column_stack([r1*np.exp(2j*np.pi*a.ravel()/M),r2*np.exp(2j*np.pi*b.ravel()/M)])
    sig=.15
    p=levels.setup(len(z),42510000)
    p=levels.expose(p,z)
    for name in ('gamma','delta','force','clock'):p[name][:]=0
    p['sigma'][:]=sig
    label=F(z,p['sigma']);f1=abs(label[0,1]);f2=abs(label[0,0])
    d=np.zeros_like(z);d[:,1]=z[:,1]/r2
    prime=abs(jets(z,p,d,d,0*d)[1][0,1])
    v=np.zeros(12,dtype=complex);v[:3]=.04*np.array([1.,-2.,1.])
    unsigned=-r1*r1*r2*f1*v[2].real/(2*sig**2)
    marked=r1*r1*f2*(19*(prime+f1/r2)-66*r2*f1/sig**2)/(4*np.sqrt(2))
    rows=[]
    for t in (1.e-3,5.e-4,2.5e-4,1.25e-4,6.25e-5,3.125e-5,1.5625e-5,7.8125e-6):
        u=0.;s=0.
        for sign in (-1,1):
            p['kappa'][:]=t*sign
            path=levels.gen.simulate(p,42520000,eps=1.,steps=32,frames=20)
            y=F(path[:,-1],p['sigma'])[:,1]
            hist=path[:,:12,1]
            log0=(abs(z[:,1:2])**2-abs(hist)**2).sum(1)/(2*sig**2)
            cross=((hist-z[:,1:2])*v.conj()).real.sum(1)/(sig**2)
            # Likelihood ratios relative to the non-coupled density. At both test histories
            # the null posterior y-mean is zero. Computing ratios avoids underflow.
            u+=(y*np.exp(log0)*np.sinh(cross)).mean().real
            s+=.5*sign*(label[:,0].conj()*y*np.exp(log0)).mean().imag
        rows.append(dict(tau=t,even=u,odd=s,even_coeff=u/t**2,even_limit=unsigned,
            odd_coeff=s/t,odd_limit=marked,even_err=abs(u/t**2/unsigned-1),odd_err=abs(s/t/marked-1)))
    save('curvature',rows)
    last=rows[-1]
    assert max(last['even_err'],last['odd_err'])<1.e-4
    assert min(abs(unsigned),abs(marked))>.01
    print(last)
    return dict(even_error=last['even_err'],odd_error=last['odd_err'],phase_pairs=len(z))
if __name__=='__main__':
    e=curvature()
    print(e)
    record('sharp_check',dict(**e,**probe()))
