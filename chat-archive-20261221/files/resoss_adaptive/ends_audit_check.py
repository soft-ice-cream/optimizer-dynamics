"""Independent full covariance/intercept checks of frozen endpoint integrals."""
from common import np,save
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.fft import dct
from ends_audit_direct import (frame,slots,clock_rule,evidence,INNER,OUTER,AMP,
                               _mass,sensor_rule)
import ends_audit_local as local
from period_core import draws
from period_bounded import simulate
from math import sqrt,pi,exp

def radial_probability(x,s,polar):
    # Direct quadrature of the local intercept density.
    lo=(INNER-x)/s;hi=(OUTER-x)/s
    peak=np.clip(0.,lo,hi)
    def fn(t):
        return (x+s*t if polar else 1.)*exp(.5*(peak*peak-t*t))/sqrt(2.*pi)
    points=peak+np.array([-10.,-5.,-1.,0.,1.,5.,10.])
    ans=quad(fn,lo,hi,epsabs=1.e-13,points=points[(points>lo)&(points<hi)])[0]
    return np.log(ans)-.5*peak*peak

def full(y,m,tau,chart,thermal=2,clock=2,sensor=3):
    K=len(y)
    polar=chart!='cartesian'
    yy=y[None,:,:]
    if chart=='local':
        output=local.evidence(yy,m,tau,thermal=thermal,clock=clock,sensor=sensor)
        z,h,r,trend,w,link,base,bias=local.frame(yy,m,tau)
        # Reconstruct raw polar chart from the filtered pilot independently.
        Y=y.copy()
        angle=y.mean(0)
        unit=angle/abs(angle)
        r0=np.clip(abs(angle),.2,1.7)
        pilot_modes=dct(Y,type=2,norm='ortho',axis=0)
        s=sensor_rule((pilot_modes[1:]*unit.conj())[None,:],r0[None,:],w,m,0)[0][0,:,0]
        C0=.465*.1375+(.5**2+.5*1.75+1.75**2)/3.*np.array([1.,m**2])*r0**2
        O=dct(np.eye(K),type=2,norm='ortho',axis=0)
        c=w[:,None]*C0
        pilot=angle+O[1:].T@(pilot_modes[1:]*c/(c+s))
        axis=np.unwrap(np.angle(pilot),axis=0)
        mid=axis.mean(0)
        local_angle=np.exp(1j*axis)
        a=y*local_angle.conj()
        radius=np.clip(a.real.mean(0),.2,1.7)
        record=a+1j*radius*(axis-mid)
    else:
        output=evidence(yy,m,tau,thermal=thermal,clock=clock,sensor=sensor,chart=chart)
        z,h,r,trend,w,link,base=frame(yy,m,tau,chart=chart)
        bias=np.ones((1,2))
        radius=np.clip(r[0],.2,1.7)
        if polar:
            axis=np.unwrap(np.angle(y),axis=0)
            mid=axis.mean(0)
            record=abs(y)+1j*radius*(axis-mid)
        else:
            mid=np.angle(y.mean(0))
            record=y*np.exp(-1j*mid)
    U=slots(z,r,w,m,thermal,sensor,True)[0]
    vel,logp=clock_rule(clock)
    if chart not in ('local','moving'):
        axis=np.broadcast_to(mid,(K,2))
    state=radius*np.exp(1j*axis)
    R=1j*2**(-.5*(m+1))*np.column_stack([m*state[:,0].conj()**(m-1)*state[:,1],state[:,0]**m])*np.exp(-1j*axis)
    dir_path=AMP*tau/K*(np.cumsum(R,0)-.5*R)
    O=dct(np.eye(K),type=2,norm='ortho',axis=0)
    geometry=max(np.max(abs(O[1:]@dir_path-h[0])),np.max(abs(O[1:]@record-z[0])),
                 np.max(abs(dir_path.mean(0).real-base[0])))
    kernel=np.minimum.outer(np.arange(K),np.arange(K))+.5-np.eye(K)/6.
    low=O[1:]@kernel@O[1:].T*tau/K
    link_check=O[1:]@kernel.mean(1)*tau/K
    geometry=max(geometry,np.max(abs(low-np.diag(w))),np.max(abs(link_check-link)))
    P=np.tile(np.eye(4),(K,1))
    observed=np.column_stack([record.real,record.imag])
    vals=[]
    for l,(v,lp)in enumerate(zip(vel,logp)):
        for b in (0,1):
            for node in U[0]:
                for other in U[1]:
                    D,g,var,logprior=np.column_stack([node,other])
                    speed=np.sqrt(v)*np.array([1.,m])
                    k=speed*radius
                    cov=np.diag(np.tile(D,2))
                    cov[2:,2:]+=np.outer(k,k)if b else np.diag(k*k)
                    V=np.kron(np.eye(K),np.diag(np.tile(var,2)))+np.kron(kernel*tau/K,cov)
                    W=np.linalg.inv(V)
                    S=np.linalg.inv(P.T@W@P)
                    logscale=-.5*(np.linalg.slogdet(V)[1]-np.linalg.slogdet(S)[1])+2*np.log(K)
                    drift=-g*radius
                    z0=observed.copy()
                    if polar:
                        drift+=.5*D/radius
                        z0[:,:2]-=variance_bias(bias[0],var,radius)
                    else:drift-=.5*speed*speed*radius
                    z0[:,:2]-=(np.arange(K)[:,None]+.5)*tau/K*drift
                    score=[]
                    for sign in (1.,-1.):
                        obs=(z0-sign*np.column_stack([dir_path.real,dir_path.imag])).ravel()
                        mode=S@P.T@W@obs
                        e=obs-P@mode
                        density=logscale-.5*e@W@e
                        density+=sum(radial_probability(mode[i],sqrt(S[i,i]),polar)for i in (0,1))
                        score.append(density+lp-np.log(2.)+logprior.sum())
                    vals.append(score)
    dense=logsumexp(vals,axis=0)
    return geometry,np.max(abs(dense-output[0]))

def variance_bias(fraction,var,radius):
    return fraction*var/(2*radius)

def run():
    rows=[]
    for m in (1,2,3):
        for K,c in ((2,.01),(4,.1),(7,.36),(12,1.)):
            seed=2501000000+100*m+K
            tau=c/K
            d=draws(1,K,m,seed)
            y=simulate(d,m,.24,tau)[0][0]
            for chart in ('cartesian','polar','moving','local'):
                a,b=full(y,m,tau,chart)
                fn=local.evidence if chart=='local' else evidence
                kw={}if chart=='local'else dict(chart=chart)
                batch=np.stack([y,y*np.array([1.,-1.])])
                logits=fn(batch,m,tau,**kw)
                flip=np.max(abs(logits[0]-logits[1,::-1]))
                row=dict(m=m,K=K,c=c,seed=seed,chart=chart,geometry=a,log=b,sign=flip)
                assert max(a,b,flip)<2.e-8,row
                rows.append(row)
            print(m,K,round(max(x['log']for x in rows),12),flush=True)
    save('ends_audit_check',rows)
    print({k:max(x[k]for x in rows)for k in ['geometry','log','sign']})
if __name__=='__main__':run()
