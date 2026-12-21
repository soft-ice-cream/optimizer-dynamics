"""Centered finite-sensor controls on exactly the same primitive draws.

The Gaussian proxy shares the sensor mean, difference variance, slope and
their exact zero-process parameter tangents. Positive lambda adds the
matched slow-process slope. No physical unknown is needed at inference.
"""
from common import np,save
from period_core import S, quadrature, draws
from readrisk_core import context,response,feature
from gramaudit_anti import clipped, projected, full_moments, outer
from gramaudit_sensor_prior import prior
from gramaudit_moments import AMP,contrasts

SEED=3189650000


def mean_tangent(x,m,K):
    # Deterministic first-period displacement at normalized impulse scale 1/S.
    # Later periods gain R per cycle. The first half-kick modifies the common
    # mean only because the initial position sample precedes the velocity kick.
    w=2.*np.pi*np.array([1.,m])/S
    c,s=np.cos(w),np.sin(w)
    q=np.sqrt(2.)*x.real
    p=-np.sqrt(2.)*x.imag
    dq,dp=np.zeros_like(q),np.zeros_like(p)
    out=np.zeros_like(x)
    a=quadrature(m)
    g=a[:,0]+1j*a[:,1]
    for i in range(S):
        out+=g[:,i]*dq
        f1=m*q[:,0]**(m-1)*q[:,1]
        f2=q[:,0]**m
        u=dp-(.5 if i==0 else 1.)*np.column_stack([f1,f2])/S
        dq,dp=c*dq+s*u,c*u-s*dq
        p,q=c*p-s*q,c*q+s*p
    return (out+.5*(K-1)*response(x,m))/K**1.5


def signed(d,heat,sensor):
    assert abs(heat)==abs(sensor)==1
    if heat<0:
        d=d[:7]+(-d[7],-d[8],d[9])
    if sensor<0:
        d=d[:9]+(-d[9],)
    return d


class Sensor:
    def __init__(self,d,m,la,t):
        K=d[7].shape[1]
        self.K,self.m,self.la,self.t=K,m,la,t
        x=(d[0]-1j*d[1])/np.sqrt(2.)
        sig=d[6]
        e=d[9][...,0]+1j*d[9][...,1]
        a=contrasts(K)[0]
        raw=.25*sig**2*np.mean(abs(np.diff(e,axis=1))**2,axis=1)
        self.x,self.s=x,clipped(raw)
        self.eta=sig*e.mean(1)
        self.f=sig*np.einsum('nki,k->ni',e,a)
        self.noise=projected(d,m,la)[1]-self.f
        R=response(x,m)
        self.ds=(sig*((e[:,-1]-e[:,0]).conj()*R).real*
                 (raw==self.s)/(2.*(K-1)*K**1.5))
        self.dx=mean_tangent(x,m,K)
        self.df=(a@a)*R

    def read(self,heat=1,sensor=1):
        m=self.m
        x0=self.x+sensor*self.eta
        norm=np.maximum(1.,abs(x0)/1.6)
        x=x0/norm
        delta=self.dx
        dx=delta/norm-x*(x0.conj()*delta).real/np.maximum(1.e-12,abs(x0)**2)*(norm>1.)
        f=sensor*self.f+heat*self.noise
        df=self.df
        s,ds=self.s,sensor*self.ds
        r=response(x,m)
        a=x[:,0].conj()**(m-1)*dx[:,1]
        if m>1:
            a+=(m-1)*x[:,0].conj()**(m-2)*x[:,1]*dx[:,0].conj()
        dr=1j*m*2.**(-.5*(m+1))*np.column_stack([a,x[:,0]**(m-1)*dx[:,0]])
        F=context(x,s)
        dF=(1.-F*F)*np.column_stack([np.zeros(len(F)),5.*(x.conj()*dx).real,.8*ds/s])
        g=(r.conj()*f).real/s
        dg=(((r.conj()*df+dr.conj()*f).real-g*ds)/s).sum(1)
        z=g.sum(1)
        return F*z[:,None],F*dg[:,None]+dF*z[:,None]

    def moments(self,heat=1,sensor=1):
        Z,V=self.read(heat,sensor)
        return outer(Z),(.5*AMP*(1.-self.t**2))[:,None]*V


def check():
    rows=[]
    for m in (1,2,3):
        for K in (12,48,192,512):
            key=SEED+m*1000+K
            d=draws(16,K,m,key)
            t=np.random.default_rng(key+1).uniform(-1.,1.,len(d[0]))
            null=Sensor(d,m,0.,t)
            o=Sensor(d,m,.1,t)
            for s in (1,-1):
                for a in (1,-1):
                    e=d[9][...,0]+1j*d[9][...,1]
                    y=null.x[:,None,:]+s*d[6][:,None,:]*e
                    dy=(null.dx[:,None,:]+contrasts(K)[0][None,:,None]*
                         response(null.x,m)[:,None,:])
                    Z,T=feature(y,m,dy)
                    u,v=null.read(a,s)
                    aa,bb=o.read(a,s)
                    cc,dd=Sensor(signed(d,a,s),m,.1,t).read()
                    e1=np.max(abs(u-Z))
                    e2=np.max(abs(v-T))
                    e3=max(np.max(abs(aa-cc)),np.max(abs(bb-dd)))
                    assert max(e1,e2,e3)<1.e-8,(m,K,a,s,e1,e2,e3)
                    rows.append(dict(m=m,K=K,heat=a,sensor=s,seed=key,
                                     feature=e1,tangent=e2,sign=e3))
    save('gramaudit_sensor_control',rows)
    print({k:max(z[k]for z in rows)for k in ('feature','tangent','sign')},flush=True)


if __name__=='__main__':check()
