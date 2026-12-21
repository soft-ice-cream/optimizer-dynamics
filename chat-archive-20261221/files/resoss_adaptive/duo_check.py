"""Independent nonreciprocal vector simulator and explicit null-coordinate score test."""
from common import *
from duo_physics import labels,velocity,draws,quadrature,TAU,S
from period_shift import clock_stats
import period_flow_kernel as pf
import period_tangent_resonant as ptr
import period_bounded as pb
from efficiency_audit_tail import zero_tail
def replay(data,m,t,tau=TAU):
    n,K=data[7].shape[:2]
    x=data[0].copy()
    p=data[1].copy()
    h=tau/(K*S)
    g=np.exp(-2*data[3]*h)
    std=np.sqrt(data[2]*(1.-g*g))
    q=np.zeros_like(data[7])
    for k in range(K):
        for j in range(S):
            q[:,k,:,j]=x
            y=np.sign(x)*np.maximum(0.,np.abs(x)-4.)
            val=x-y+y/(1.+y**4)**.25
            jac=(1.+y**4)**(-1.25)
            f=jac*np.column_stack([m*val[:,0]**(m-1)*val[:,1],val[:,0]**m])
            z=-h*(.5 if j==k==0 else 1.)*t*f
            ph=2*np.pi/S*np.array([1.,m])+h*data[4]+np.sqrt(h)*data[5]*data[8][:,k,:,j]
            a=(x-1j*(g*(p+z)+std*data[7][:,k,:,j]))*np.exp(1j*ph)
            x,p=a.real,-a.imag
    zero=np.zeros_like(q)
    d=pb._local(data[2],data[3],zero,np.zeros(n),q,zero,zero,zero,zero,zero,m,tau)[-2]
    u=data[7]+t[:,None,:,None]*d
    return q,u,d
def reference(data,m,t,tau):
    n=len(t)
    q,u,d=replay(data,m,t,tau)
    z=np.zeros_like(q)
    flat=data[:7]+(u,)+data[8:]
    y=pb.simulate(flat,m,0.,tau)[0]
    v=velocity(data,m,y,tau)
    def dot(a,b):return np.sum(a*b,(1,2,3))
    out={k:np.zeros((n,2))for k in ('heat','path','energy','clock','fc')}
    xi=data[7]
    a=t[:,None,:,None]
    for l in range(2):
        h=np.broadcast_to(v[:,:,:,l,None],u.shape).copy()
        f=pf.fields(flat,m,0.,h,tau)
        e=np.zeros_like(d);e[:,:,l]=d[:,:,l]
        sel=np.zeros_like(q);sel[:,:,l]=f.covqu[:,:,l]
        trace=pb._local(data[2],data[3],z,np.zeros(n),q,z,z,sel,z,z,m,tau)[1]
        adj=pb._local(data[2],data[3],xi*a,np.zeros(n),q,u,z,z,z,z,m,tau)[-1]
        path=dot(e,xi)
        heat=path-dot(e,u-f.uhat)+trace+pf.covariance(f,(z,e),(adj,d*a))
        clock=clock_stats(data,h)[0]-f.ell-dot(adj,f.qdot)-dot(d*a,f.udot)
        for k,w in [('path',path),('energy',dot(e,e)),('heat',heat),('clock',clock),('fc',heat+clock)]:out[k][:,l]=w
    return y,out
def norm(x,y):return np.max(abs(x-y)/(1.+abs(y)))
def check():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau)in enumerate([(4,.03),(12,.72),(22,.43)]):
            b=1980000000+m*1000+j*5
            n=96
            d=draws(n,K,m,b)
            t=np.random.default_rng(b+1).uniform(-.8,.8,(n,2))
            t[:10,0]=0.
            t[10:20,1]=0.
            d[0][20:30,:]=[4.1,4.23]
            d[1][20:30,:]=[.3,-.68]
            t[20:30,:]*=.15
            for blind in (False,True):
                a=zero_tail(d)if blind else d
                y,L=labels(d,m,t,tau,blind=blind)
                z,R=reference(a,m,t,tau)
                e=dict(obs=norm(y,z),**{k:norm(L[k],R[k])for k in R})
                v,p=labels(a,m,t[:,0,None],tau)
                w,ref,_=ptr.labels(a,m,t[:,0],tau)
                e.update(pooled=max(norm(v,w),norm(p['fc'].sum(1),ref['force_clock'])))
                y0,p0=labels(d,m,t,tau,fast=True)
                e.update(fast=norm(y0,y))
                assert max(e.values())<1.e-6,(m,K,blind,e)
                rows.append(dict(m=m,K=K,tau=tau,blind=blind,**e))
                print(m,K,blind,max(e.values()),flush=True)
    save('duo_check',rows)
if __name__=='__main__':check()
