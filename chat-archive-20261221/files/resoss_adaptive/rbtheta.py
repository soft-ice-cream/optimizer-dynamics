"""Conditional integration over the unknown physical coupling, on a fixed null chart.
All teacher-only arrays are produced here. The readout sees only pr.features(y).
"""
from common import *
from period_core import TAU,draws
from period_shift import clock_stats,mask,smooth
from period_bounded import simulate,_local
import period_flow_kernel as pf
import period_tangent_resonant as tr
from posterior_data import AMP,proxies,coupling,pr,load,dump
from posterior_moments import polynomials,gram
from functools import lru_cache
from scipy.special import softmax
def dot(u,v):return np.einsum('nkij,nkij->n',u,v)
def chart(data,m,t,tau=TAU,full=False):
    """Polynomial coefficients of the joint and projected scores in theta.
    Keep u, the clocks and observer error fixed when changing theta.
    """
    t=np.broadcast_to(t,(len(data[0]),)).copy()
    y,q,u=simulate(data,m,t,tau)
    v=tr.direction(data,m,y,tau)
    p=pf.fields(data[:7]+(u,)+data[8:],m,0.,v,tau)
    if max(abs(y-p.y).max(),abs(q-p.q).max())>1.e-8:raise ArithmeticError('Affine chart failed')
    def local(e):return _local(data[2],data[3],e,t,q,u,p.uhat,p.covqu,p.qdot,p.udot,m,tau)
    H,ctr,_,d,ju=local(u)
    D=dot(d,d)
    jd=local(d)[-1]
    zero=np.zeros_like(d)
    null=(zero,d)
    force_1=pf.covariance(p,null,(ju,d))-D
    force_2=-pf.covariance(p,null,(jd,zero))
    C0=clock_stats(data,v)[0]-p.ell
    C1=-dot(ju,p.qdot)-dot(d,p.udot)
    C2=dot(jd,p.qdot)
    coeff=dict(path=np.column_stack([H,-D,np.zeros_like(H)]),
        force=np.column_stack([H+ctr,force_1,force_2]),
        clock=np.column_stack([C0,C1,C2]))
    coeff['fc']=coeff['force']+coeff['clock']
    if full:return y,coeff,q,u,d
    return y,coeff
def values(poly,t):
    a,b,c=[poly[:,k].reshape(-1,*([1]*(np.ndim(t)-1))) for k in range(3)]
    return a+t*(b+c*t)
@lru_cache(None)
def nodes(k):
    return np.polynomial.legendre.leggauss(k)
def posterior(path,amp=AMP,order=40):
    """Integrate p(t|U,c,chi) on [-1,1], t=theta/amp.
    Cut only tails whose density relative to the mode is below exp(-50).
    """
    H=amp*path[:,0]; D=-amp**2*path[:,1]
    if np.min(D)<0.:raise ValueError('Invalid joint curvature')
    mode=np.clip(H/np.maximum(1.e-300,D),-1.,1.)
    grad=H-mode*D
    span=100./np.maximum(1.e-100,np.sqrt(grad**2+100.*D)+abs(grad))
    a=np.maximum(-1.,mode-span)
    b=np.minimum(1.,mode+span)
    x,w=nodes(order)
    t=(b+a)[:,None]*.5+(b-a)[:,None]*.5*x
    logw=t*(H[:,None]-.5*D[:,None]*t)+np.log(w)
    return t,softmax(logw,axis=1)
def terms(path,fc,k=6,amp=AMP,order=40):
    t,w=posterior(path,amp,order)
    P,Q=polynomials(t,k)
    base=np.einsum('nt,ntj->nj',w,P)
    def score(c):return np.einsum('nt,ntj->nj',w*(amp*values(c,t*amp)),Q)
    # The conditional expectation of the raw Stein correction is exactly zero.
    return base,score(fc)-base,score(path)-base
def project(base,delta,energy,amp=AMP):
    D,C=gram(base.shape[1])
    system=np.diag(D)+np.asarray(energy)[...,None,None]*(amp*amp)*C
    c=np.linalg.solve(system,delta[...,None])[...,0]
    return base+D*c
def check():
    rows=[]
    for m in (1,2,3):
        for rare in (False,True):
            seed=1750000000+m*200+int(rare)
            data=draws(256,12,m,seed)
            if rare:
                data[0][:]=np.array([4.3,4.1])
                data[1][:]=np.array([-.8,.4])
            rng=np.random.default_rng(seed+8)
            t=rng.uniform(-.22 if rare else -.8,.22 if rare else .8,256)
            y,cf,q,u,d=chart(data,m,t,full=True)
            t1=t+.06*rng.normal(size=len(t))
            xi=u-t1[:,None,None,None]*d
            y1,ell,_=tr.labels(data[:7]+(xi,)+data[8:],m,t1)
            a,b,c=terms(cf['path'],cf['fc'])
            p,v,w=terms(cf['path'],cf['fc'],order=80)
            errors=[np.max(abs(y-y1))]
            for k,j in (('path','path'),('force','force'),('fc','force_clock')):
                ref=ell[j]
                errors.append(np.max(abs(ref-values(cf[k],t1))/(1.+abs(ref))))
            errors.extend([np.max(abs(a-p)),np.max(abs(b-v)),np.max(abs(c))])
            print(m,rare,errors,flush=True)
            assert max(errors)<5.e-7
            rows.append(dict(m=m,rare=rare,n=len(y),**dict(zip(['replay','raw','force','fc','moment','diff','stein'],errors))))
    save('rbtheta_check',rows)
if __name__=='__main__':check()
