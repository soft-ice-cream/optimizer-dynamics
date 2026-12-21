"""Observation-only resonant features. Two clock hypotheses, full angular contrast.

The skip logit is the local-frame Gaussian likelihood with a point estimate
of the sensor scales. A small readout can learn its deviations from exact
physics, instead of seeing the latent clock, prior draw or the future.
"""
from common import *
from period_core import njit
from posterior_gate import AMP
from ends_audit_local import frame
from ends_audit_direct import sensor_rule,_mass
from mixture_limit import D0,V0
from math import sqrt,log,exp,tanh
@njit
def _head(z,h,r,trend,w,link,base,corr,sigma2,m,tau,b):
    n,T=z.shape[:2];K=T+1
    # Shape statistics odd and even under sign reversal of the high carrier.
    out=np.zeros((n,26))
    ctx=np.zeros((n,37))
    var=np.empty((T,2))
    clock=np.empty(2)
    for i in range(n):
        for c in range(2):
            p=min(1.7,max(.2,r[i,c]))
            clock[c]=p*sqrt(V0)*(m if c else 1.)
            sensor=sigma2[i,c]
            force=.5*D0/p-.1375*p
            loc=r[i,c]-.5*tau*force-.5*corr[i,c]*sensor/p
            delta=base[i,c]
            v=sensor/K+tau*D0/3.
            signal=0.;noise=0.;strength=0.
            err=0.;avg=0.
            for j in range(T):
                a=sensor+D0*w[j]
                var[j,c]=a
                u=z[i,j,c].real-force*trend[j]
                s=h[i,j,c].real
                signal+=u*s/a
                noise+=u*s*sensor/(a*a)
                strength+=s*s/a
                err+=u*u/a
                if j==0:
                    out[i,12+c]=u*s/a
                    ctx[i,22+c]=u*u/a
                if j%2:avg+=u*u/a
                g=link[j]*D0
                loc-=g*u/a
                delta-=g*s/a
                v-=g*g/a
            sd=sqrt(v)
            out[i,c]=signal;out[i,2+c]=noise
            out[i,4+c]=.5*(_mass(loc-delta,sd,True)-_mass(loc+delta,sd,True))
            out[i,20+c]=delta
            out[i,22+c]=h[i,0,c].real
            out[i,24+c]=h[i,0,c].imag
            ctx[i,c]=r[i,c]
            ctx[i,2+c]=log(sensor)
            ctx[i,4+c]=log(1.+strength/(b*b))
            ctx[i,6+c]=min(5.,max(-5.,(loc-sqrt(.45))/sd))
            ctx[i,8+c]=min(5.,max(-5.,(sqrt(1.85)-loc)/sd))
            ctx[i,10+c]=err/T
            ctx[i,12+c]=avg/max(1,T//2)
            ctx[i,14+c]=log(v)
        # Each term C^{-1} x is represented in both clock hypotheses.
        g=0.;a0=0.;a1=0.;u0=0.;u1=0.;w0=0.;w1=0.;own=0.
        for j in range(T):
            W=w[j];a=var[j,0];c=var[j,1]
            A=a+W*clock[0]**2;C=c+W*clock[1]**2;B=W*clock[0]*clock[1]
            det=a*C+c*W*clock[0]**2
            x=z[i,j,0].imag;y=z[i,j,1].imag
            X=h[i,j,0].imag;Y=h[i,j,1].imag
            j0=x/A;j1=y/C
            k0=(C*x-B*y)/det;k1=(A*y-B*x)/det
            out[i,6]+=j0*X;out[i,7]+=j1*Y
            out[i,8]+=k0*X;out[i,9]+=k1*Y
            if j==0:
                out[i,14]=j0*X;out[i,15]=j1*Y
                out[i,16]=k0*X;out[i,17]=k1*Y
                ctx[i,24]=x*j0;ctx[i,25]=y*j1;ctx[i,26]=x*y/sqrt(A*C)
            if j==1:ctx[i,27]=x*y/sqrt(A*C)
            dx=(k0-j0)*x+(k1-j1)*y
            ds=(X*(C*X-B*Y)+Y*(A*Y-B*X))/det-X*X/A-Y*Y/C
            g+=.5*(log(A*C/det)-dx-ds)
            a0+=x*j0;a1+=y*j1
            if j%2:
                u0+=x*j0;u1+=y*j1
                own+=.5*(log(A*C/det)-dx)
            w0+=X*X/A+Y*Y/C
            w1+=X*X/A+Y*Y/C+ds
            if j<2:ctx[i,28+j]=.5*(log(A*C/det)-dx-ds)
        p=1./(1.+exp(-min(50.,max(-50.,g))))
        independent=out[i,6]+out[i,7]
        shared=out[i,8]+out[i,9]
        out[i,10]=p*(out[i,8]-out[i,6])
        out[i,11]=p*(out[i,9]-out[i,7])
        out[i,18]=.5*(np.logaddexp(independent,g+shared)-np.logaddexp(-independent,g-shared))
        out[i,19]=out[i,0]+out[i,1]+out[i,4]+out[i,5]+out[i,18]
        ctx[i,16]=a0/T;ctx[i,17]=a1/T
        ctx[i,18]=u0/max(1,T//2);ctx[i,19]=u1/max(1,T//2)
        ctx[i,20]=log(1.+max(0.,w0)/(b*b));ctx[i,21]=log(1.+max(0.,w1)/(b*b))
        ctx[i,30]=p;ctx[i,31]=min(12.,max(-12.,g))
        ctx[i,32]=min(12.,max(-12.,own))
        ctx[i,33]=log(1.+(independent/b)**2)
        ctx[i,34]=log(1.+(shared/b)**2)
        ctx[i,35]=log(1.+(out[i,19]/b)**2)
        ctx[i,36]=log(1.+((out[i,4]+out[i,5])/b)**2)
    return out/b,ctx

def extract(y,m,tau):
    if m not in (1,2,3)or tau<=0. or y.ndim!=3 or y.shape[-1]!=2 or y.shape[1]<3 or not np.iscomplexobj(y)or not np.isfinite(y).all():
        raise ValueError('Expected batch of two-channel period observations')
    z,h,r,trend,w,link,base,corr=frame(y,m,tau)
    var=sensor_rule(z,r,w,m,0)[0][:,:,0]
    b=AMP*np.sqrt(y.shape[1])*tau
    o,e=_head(z,h,r,trend,w,link,base,corr,var,m,tau,b)
    return dict(odd=o,even=e,mixed=o[:,19])
def shortcut(y,m,tau):
    return extract(y,m,tau)['mixed']*AMP*np.sqrt(y.shape[1])*tau
def check():
    from period_core import draws
    from period_bounded import simulate
    from ends_audit_local import predict
    rows=[]
    for m in (1,2,3):
        for K,la in ((12,.03),(12,.36),(12,1.),(12,8.64),(48,.1),(48,1.)):
            tau=la/K
            d=draws(512,K,m,2700000000+m*2000000+K*10000+int(la*1.e3))
            y=simulate(d,m,AMP,tau)[0]
            u=predict(y,m,tau,thermal=1,clock=1,sensor=0)
            x=extract(y,m,tau);v=x['mixed']*AMP*np.sqrt(K)*tau
            a=extract(y*np.array([[1.,-1.]]),m,tau)
            err=abs(u-v)
            e=abs(x['even']-a['even']).max()
            o=abs(x['odd']+a['odd']).max()
            print(m,K,la,err.max(),e,o,flush=True)
            assert max(err.max(),e,o)<1.e-7
            rows.append(dict(m=m,K=K,la=la,logit=err.max(),even=e,odd=o,rms=np.sqrt(np.mean(v*v))))
    save('ends_layer_check',rows)
if __name__=='__main__':check()
