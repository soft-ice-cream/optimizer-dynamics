"""Direct log-standard-deviation integration and physical replay diagnostics."""
from common import np,save
from scipy.integrate import quad
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from gram_control import matched
from readrisk_core import response,feature
from slowpair import control_bundle
from gramaudit_sigma_check import statics
from gramaudit_sigma_rb import (LO,HI,sensor_energy,precision_rank,precision_quantile,
                                reflected_sigma,posterior_variance,calibrate)

KEY=3180507000


def reference(s,e,K):
    # Integrate the actual likelihood in log sigma. No special-function CDF
    # or Gamma identity is used in the reference integral.
    c=np.sqrt(e/(2.*K-1.))
    root=np.sqrt(K-.5)
    left=max(-23.,root*np.log(LO/c))
    right=min(48.,root*np.log(HI/c))
    x=root*np.log(s/c)
    assert left<=x+1.e-10 and x<=right+1.e-10
    def value(y,p):
        u=y/root
        log=-(K-.5)*(np.expm1(-2.*u)+2.*u)
        return np.exp(log+p*u)
    def inte(a,b,p):
        if b-a<1.e-16:return 0.
        return quad(value,a,b,args=(p,),points=[0.] if a<0.<b else None,
                    epsabs=5.e-14,epsrel=2.e-12,limit=200)[0]
    normal=inte(left,right,0)
    return inte(max(left,x),right,0)/normal,c*c*inte(left,right,2)/normal


def quantiles():
    rows=[]
    for i,K in enumerate((2,3,7,12,48,192,768,3072,65536)):
        seed=KEY+20+i
        rng=np.random.default_rng(seed)
        s=rng.uniform(LO,HI,(8192,2))
        e=s*s*rng.chisquare(2*K,s.shape)
        u=precision_rank(s,e,K)
        z=precision_quantile(u,e,K)
        r=reflected_sigma(s,e,K)
        v=precision_rank(r,e,K)
        y=reflected_sigma(r,e,K)
        post=posterior_variance(e,K)
        p0=np.r_[np.arange(20),np.argmin(s[:,0]),np.argmax(s[:,0]),
                 np.argmin(u[:,0]),np.argmax(u[:,0]),np.argmin(e[:,0]),np.argmax(e[:,0])]
        ref=np.array([reference(s[k,0],e[k,0],K)for k in p0])
        err=dict(ref_rank=np.max(abs(u[p0,0]-ref[:,0])),
                 ref_var=np.max(abs(post[p0,0]/ref[:,1]-1.)),
                 involution=np.max(abs(s-y)),inverse=np.max(abs(z-s)),
                 symmetric=np.max(abs(u+v-1.)))
        assert max(err.values())<2.e-9,err
        rows.append(dict(K=K,seed=seed,n=len(u),reference=len(ref),
                         mean=u.mean(),std=u.std(),corr=np.corrcoef(u.ravel(),e.ravel())[0,1],**err))
    save('gramaudit_sigma_rb_check',rows)
    print('reference',len(rows),{k:max(t[k]for t in rows)for k in err},flush=True)


def alternate(d,sigma):
    v=d[6]/sigma
    return d[:6]+(sigma,)+d[7:9]+(d[9]*v[:,None,:,None],)


def data(d,m,la,t):
    x,c=statics(d)
    return dict(x=x,D=c[:,:2],v=d[5],shared=c[:,3],V=d[6]**2,
                proxy=gaussian(d,m,la)[2],K=d[7].shape[1],m=m,la=la,t=t,
                sensor_energy=sensor_energy(d))


def prepare():
    rows=[]
    for i,(K,m,la) in enumerate((K,m,la)for K in (7,12,48,192)
                               for m in (1,2,3)for la in (.03,1.)):
        seed=KEY+4*i+100
        d=draws(16,K,m,seed)
        t=np.random.default_rng(seed+1).uniform(-1.,1.,len(d[0]))
        n=len(t)
        E=sensor_energy(d)
        s=reflected_sigma(d[6],E,K)
        d1=alternate(d,s)
        a,b=(data(q,m,la,t)for q in (d,d1))
        p,q=control_bundle(a,seed+2),control_bundle(b,seed+2)
        post=calibrate(a,seed+2)
        second=calibrate(b,seed+2)
        ref=.5*(np.column_stack([p['mp'],p['ma']])+np.column_stack([q['mp'],q['ma']]))
        err=dict(energy=np.max(abs(E-sensor_energy(d1))),
                 true=max(np.max(abs(simulate_one(d,m,u,la/K,False,False)[0]-
                              simulate_one(d1,m,u,la/K,False,False)[0]))for u in (t,-t)),
                 proxy=np.max(abs(a['proxy']-b['proxy'])),posterior=np.max(abs(ref-post)),
                 reverse=np.max(abs(post-second)))
        # Check the orthogonal Gram control at mean conditional sensor variance.
        M0=matched(d,m,la)[1]
        M1=matched(d1,m,la)[1]
        e=d[6][:,None,:]*(d[9][...,0]+1j*d[9][...,1])
        from gram_control import fv,constants
        x,sh,_=fv(a['x'],e)
        r=abs(response(x,m)/sh)**2
        delta=constants(K)[0]*np.sum(r*(s*s-d[6]**2),axis=1)
        scale=1.+abs(M0['V'])+abs(M1['V'])
        err['k0']=np.max(abs(M1['K0']-M0['K0']-delta)/scale)
        err['V']=np.max(abs(M1['V']-M0['V']-delta)/scale)
        err['fixed']=max(np.max(abs(M0[k]-M1[k])/(1.+abs(M0[k])))for k in ('g','I','F','sensor'))
        d2=alternate(d,np.sqrt(posterior_variance(E,K)))
        M2=matched(d2,m,la)[1]
        err['exact']=np.max(abs(M2['V']-(M0['V']-M0['K0']+
                              constants(K)[0]*np.sum(r*d2[6]**2,axis=1)))/scale)
        # The exact conditional covariance identity is matrix-valued.
        def ctrl(Q):
            return sum(np.tanh(feature(Q[key],m))*(Q[mu]-sg*t)[:,None]
                       for key,mu,sg in (('yp','mp',1.),('ya','ma',-1.)))*np.sqrt(K)/la*.5
        A,B=ctrl(p),ctrl(q)
        norm=np.linalg.norm(A.T@A+B.T@B)
        pair=.5*(A+B)
        err['cov']=np.max(abs(.5*(A.T@A+B.T@B)-pair.T@pair-.25*(A-B).T@(A-B)))/(1.+norm)
        assert max(err.values())<2.e-9,err
        rows.append(dict(K=K,m=m,la=la,n=n,seed=seed,**err))
    save('gramaudit_sigma_rb_physical',rows)
    print('physical',len(rows),{k:max(r[k]for r in rows)for k in err},flush=True)


if __name__=='__main__':
    quantiles()
    prepare()
