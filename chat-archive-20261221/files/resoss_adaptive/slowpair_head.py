"""An observable local model for the continuous, normalized coupling t.

Return a working posterior mean, contributions from radial and angular motion,
and even context for a nonlinear residual network. No hidden variables enter.
"""
from common import *
from period_core import njit
from posterior_gate import AMP
from ends_audit_local import frame
from ends_audit_direct import _mass,slots,clock_rule
from math import sqrt,exp,log,log1p,expm1
from functools import lru_cache
@njit
def _parts(z,h,r,trend,w,link,base,bias,slot,m,tau,velocity,mass,cut,band):
    n,J=z.shape[:2];K=J+1
    M=slot.shape[2]
    # order per component: log weight, total precision, 6 linear terms,
    # two heat rates, two sensor variances, squared speed and sharing flag.
    out=np.zeros((n,2*len(velocity)*M*M,14))
    rad=np.empty((2,M,4));thermal=np.empty((2,M,J));rr=np.empty(2)
    for i in range(n):
        for l in range(2):
            rr[l]=min(1.7,max(.2,r[i,l]))
            for p in range(M):
                D,g,s,prior=slot[i,l,p]
                b=-g*rr[l]+.5*D/rr[l]
                mu=r[i,l]-.5*b*tau-.5*bias[i,l]*s/rr[l]
                off=base[i,l];var=s/K+D*tau/3.
                ell=prior;shift=prec=0.
                for j in range(J):
                    u=s+D*w[j];thermal[l,p,j]=u
                    x=z[i,j,l].real-b*trend[j];y=h[i,j,l].real
                    shift+=x*y/u;prec+=y*y/u
                    ell-=.5*(log(u)+x*x/u)
                    a=D*link[j]
                    mu-=a*x/u;off-=a*y/u;var-=a*a/u
                if var<=0.:raise ArithmeticError('Conditional initial spread')
                correction=0.
                if band:
                    sd=sqrt(var)
                    # Exact log evidence at -1,0,1. Interpolate quadratically.
                    l0=_mass(mu,sd,True)
                    lp=_mass(mu-off,sd,True)
                    la=_mass(mu+off,sd,True)
                    correction=.5*(lp-la)
                    ell+=l0
                    prec+=max(0.,2.*l0-lp-la)
                rad[l,p,0]=ell;rad[l,p,1]=prec;rad[l,p,2]=shift;rad[l,p,3]=correction
        k=0
        for t in range(len(velocity)):
            v=velocity[t]
            v0=v*rr[0]**2;v1=v*rr[1]**2*m*m
            for shared in range(2):
                cross=shared*v*m*rr[0]*rr[1]
                for p in range(M):
                    for q in range(M):
                        a0=rad[0,p];a1=rad[1,q]
                        ll=mass[t]+a0[0]+a1[0];prec=a0[1]+a1[1]
                        v2=x2=t2=f0=f1=0.
                        for j in range(J):
                            a=thermal[0,p,j]+w[j]*v0
                            c=w[j]*cross
                            kappa=c/a
                            b=thermal[1,q,j]+w[j]*v1-c*kappa
                            x=z[i,j,0].imag;y=z[i,j,1].imag-kappa*x
                            u=h[i,j,0].imag;h1=h[i,j,1].imag-kappa*u
                            ll-=.5*(log(a*b)+x*x/a+y*y/b)
                            prec+=u*u/a+h1*h1/b
                            f0+=x*u/a;f1+=y*h1/b
                            d=trend[j]*rr[1]
                            v2+=d*d/b;x2+=d*y/b;t2+=d*h1/b
                        # Integrate one time-common Gaussian detuning of
                        # matched variance, affecting only angular mode 2.
                        var=cut*cut/3.
                        c=var/(1.+var*v2)
                        ll+=.5*(c*x2*x2-log1p(var*v2))
                        f1-=c*x2*t2
                        prec-=c*t2*t2
                        u0=out[i,k]
                        u0[0]=ll;u0[1]=max(0.,prec)
                        u0[2]=a0[2];u0[3]=a1[2];u0[4]=f0;u0[5]=f1
                        u0[6]=a0[3];u0[7]=a1[3]
                        u0[8]=slot[i,0,p,0];u0[9]=slot[i,1,q,0]
                        u0[10]=slot[i,0,p,2];u0[11]=slot[i,1,q,2]
                        u0[12]=v;u0[13]=shared
                        k+=1
    return out
@lru_cache(None)
def half_nodes(order):
    t,w=np.polynomial.legendre.leggauss(order)
    if order%2 or order<2:raise ValueError('Use even Gauss-Legendre rule')
    return t[order//2:],w[order//2:]
@njit
def _summarize(parts,nodes,weights,scale):
    n,M=parts.shape[:2]
    p=np.zeros((n,12))
    c=np.zeros((n,10))
    inner=np.empty((M,4))
    for i in range(n):
        best=-1.e300
        for j in range(M):
            e=parts[i,j]
            a=e[2]+e[3]+e[4]+e[5]+e[6]+e[7]
            H=abs(a)
            b=e[1]
            x=min(1.,H/max(b,1.e-100))
            peak=x*(H-.5*x*b)
            den=ratio=m2=0.
            for k in range(len(nodes)):
                u=nodes[k]
                pos=exp(u*(H-.5*u*b)-peak)*weights[k]
                v=pos*(1.+exp(-2.*u*H))
                den+=v
                m2+=v*u*u
                if H==0.:ratio+=2.*u*u*pos
                else:ratio+=u*pos*(-expm1(-2.*u*H))/H
            if not den>0.:raise ArithmeticError('Refine the prior integral.')
            ll=e[0]+peak+log(den)
            best=max(best,ll)
            inner[j,0]=ll;inner[j,1]=ratio/den
            inner[j,2]=m2/den
            inner[j,3]=a*ratio/den
        total=0.
        for j in range(M):
            e=parts[i,j]
            q=exp(inner[j,0]-best)
            total+=q
            a=q*inner[j,1]/scale
            k=6*int(e[13])
            for t in range(6):p[i,k+t]+=a*e[2+t]
            for t in range(6):c[i,t]+=q*e[8+t]
            c[i,6]+=q*inner[j,2]
            c[i,7]+=q*inner[j,3]**2
            c[i,8]+=q*log1p(e[1]/(scale*scale))
            c[i,9]+=q*inner[j,3]
        for j in range(12):p[i,j]/=total
        for j in range(10):c[i,j]/=total
    return p,c
def components(y,m,la,thermal=1,clock=2,sensor=0,band=True,cut=1.3,moving=True):
    K=y.shape[1]
    z,h,r,tr,w,link,base,bias=frame(y,m,la/K,moving=moving)
    slot=slots(z,r,w,m,thermal,sensor,True)
    vel,mass=clock_rule(clock)
    terms=_parts(z,h,r,tr,w,link,base,bias,slot,m,la/K,vel,mass,cut,band)
    return terms,r
def observation(y,m,la,order=24,**kw):
    b=la/np.sqrt(y.shape[1])
    a,r=components(y,m,la,**kw)
    p,c=_summarize(a,*half_nodes(order),b)
    if np.max(abs(p.sum(1)*b-c[:,9]))>1.e-10:raise ArithmeticError('Channel decomposition')
    mean=y.mean(1)
    u=mean/np.maximum(abs(mean),.2)
    phase=(u[:,1]*u[:,0].conj()**m)**2
    ratio=np.abs(mean)/np.maximum(.2,r)
    k=max(.01,.01+la)
    info=np.column_stack([(r-1.)/.4,phase.real,phase.imag,(ratio-1.)*3.,
       (c[:,:2]-.064)/.05,.58*np.log(c[:,2:4]/.07**2),(c[:,4]-1.4),2.*c[:,5]-1.,
       5.*(c[:,6]-1./3.),2.*c[:,7],c[:,8]-np.log(1.+1./k),
       np.arcsinh((p.sum(1)*np.sqrt(k))**2)])
    return p,info
def predict(y,m,la,**kw):
    return observation(y,m,la,**kw)[0].sum(1)*(la/np.sqrt(y.shape[1]))
def check():
    from modalnet_data import PILOT,pilot_path
    from period_store import load
    from scipy.special import softmax,logsumexp
    rows=[]
    for i,(K,m,la)in enumerate(PILOT):
        y=load(pilot_path(i))['train']['y'][:128]
        alt=y.copy();alt[:,:,1]*=-1.
        for kw in ({},{'thermal':2,'sensor':3,'clock':3}):
            a,r=components(y,m,la,**kw)
            p,c=observation(y,m,la,**kw)
            v,k=observation(alt,m,la,**kw)
            t,w=np.polynomial.legendre.leggauss(24)
            E=a[:,:,0,None]+a[:,:,2:8].sum(2)[:,:,None]*t-.5*a[:,:,1,None]*t*t
            ref=softmax(logsumexp(E,axis=1)+np.log(w),axis=1)@t
            base=p.sum(1)*la/np.sqrt(K)
            quad=predict(y,m,la,order=72,**kw)
            rows.append(dict(i=i,K=K,m=m,la=la,sensor=kw.get('sensor',0),
               parity=max(abs(p+v).max(),abs(c-k).max()),direct=abs(base-ref).max(),
               refine=abs(base-quad).max()))
    print({k:max(x[k] for x in rows)for k in ('parity','direct','refine')})
    assert max(max(e['direct'],e['parity'])for e in rows)<1.e-10
    save('slowpair_head_check',rows)
if __name__=='__main__':check()
