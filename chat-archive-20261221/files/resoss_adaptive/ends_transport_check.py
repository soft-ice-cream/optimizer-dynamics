"""Independent differential, finite-Jacobian and local signal checks."""
from ends_transport import *
import ends_features as ef
def substitute(d,x):
    return (np.sqrt(2.)*x.real,-np.sqrt(2.)*x.imag)+d[2:]
def real(x):return np.column_stack([x.real,x.imag])
def fd(d,m,tau,t,eps):
    a=prep(d,m,tau)
    x=a['x']
    target,j=initial(a,t)
    col=[]
    for k in range(4):
        v=np.zeros_like(x)
        v[:,k%2]=eps*(1j if k>=2 else 1.)
        pos=initial(prep(substitute(d,x+v),m,tau),t)[0]
        neg=initial(prep(substitute(d,x-v),m,tau),t)[0]
        col.append(real((pos-neg)/(2.*eps)))
    S=np.linalg.slogdet(np.stack(col,axis=-1))
    assert S[0].min()>=1.
    xp,jp=initial(a,eps)
    xn,jn=initial(a,-eps)
    return dict(logjac=abs(j-S[1]).max(),d0=abs((jp-jn)/(2.*eps)+a['div']).max(),
        v0=abs((xp-xn)/(2.*eps)+a['v']).max())
def explicit(d,m,tau,x,amp):
    s=x['s']
    u,v,*_=process(d,x['initial'])
    log_prior=np.log(x['p'])-np.log1p(-x['p'])
    noise=d[9][...,0]+1j*d[9][...,1]
    alt_noise=noise+(x['y']-x['other'])/d[6][:,None,:]
    stride=2.*amp*s[:,None,None,None]
    heat=d[7]
    clock=d[8].copy()
    other_clk=d[8]+stride*v[...,None]
    common=mask(d)
    clock[common,:,1]=0.
    other_clk[common,:,1]=0.
    q=lambda z:(abs(z)**2).reshape((len(z),-1)).sum(1)
    r=.5*s*(q(heat+stride*u)-q(heat)+q(other_clk)-q(clock)+q(alt_noise)-q(noise))
    return abs(x['label']-np.tanh(.5*(r+log_prior))).max()
def verify():
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,.03),(12,.36),(12,1.),(48,1.),(12,8.64)):
            s=2110000000+100000*m+K*100+int(la*100)
            d=draws(256,K,m,s)
            tau=la/K
            rng=np.random.default_rng(s+1800)
            x=couple(d,m,tau,rng,details=True)
            l=explicit(d,m,tau,x,AMP)
            d0=fd(d,m,tau,rng.uniform(-AMP,AMP,len(d[0])),1.e-6)
            eps=2.e-5
            # A fixed sign is a one-sided sampling law. Pair both signs
            # to cancel movement of the sampled observation at first order.
            class SetSign:
                def __init__(self,s):self.s=s
                def random(self,n):return np.full(n,0. if self.s>0. else 1.)
            y,M,t=couple(d,m,tau,SetSign(1.),eps)
            neg=couple(d,m,tau,SetSign(-1.),eps)[2]
            v=ori.labels(d,m,0.,tau)[1]
            q=min(1.,1./np.sqrt(np.mean(v*v)))
            right=(abs(v-t/eps)*q).max()
            derr=(abs(v-(t+neg)/(2.*eps))*q).max()
            p=prep(d,m,tau)
            near=real(p['x'])
            for pair in ((LO,LO),(LO,HI),(HI,LO),(HI,HI)):
                f=prep(substitute(d,p['unit']*pair),m,tau)
                z,j=initial(f,AMP)
                assert abs(abs(z)-pair).max()<1.e-10
            row=dict(m=m,K=K,la=la,**d0,ratio=l,limit=derr,one_sided=right,curvature=abs(M-1.).max(),
                 meanM=x['M'].mean(),minM=x['M'].min(),maxM=x['M'].max(),second=(x['M']*x['label']**2).mean())
            print(m,K,la,*(round(row[q],11)for q in ('logjac','d0','v0','ratio','limit','curvature')),flush=True)
            assert max(d0.values())<1.e-6 and l<1.e-9
            assert derr<.002 and row['curvature']<1.e-5
            rows.append(row)
    save('ends_transport_check',rows)
if __name__=='__main__':verify()
