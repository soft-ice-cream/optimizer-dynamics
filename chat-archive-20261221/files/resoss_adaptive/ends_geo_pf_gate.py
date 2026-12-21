"""A small observation-only probability mixture and temperature calibrator."""
from common import np
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from ends_audit_direct import clock_rule
import ends_geo_quadrature as quad
import ends_geo_pf_laplace as lap

def inputs(y,m,tau,*,sensor=1,sweeps=2):
    a=quad.predict(y,m,tau,clock=3,detune=9,prior_order=7)
    b=quad.predict(y,m,tau,clock=3,detune=9,prior_order=7,sensor=2)
    z=lap.evidence(y,m,tau,clock=2,sweeps=sweeps,thermal=2,sensor=sensor)
    ell=logsumexp(z,axis=(2,3,4,5))
    c=.5*(ell[:,0]-ell[:,1])
    f=np.clip(np.column_stack([a,b,c]),-10.,10.)
    h=logsumexp(z,axis=(1,2,3))
    prob=softmax(h.reshape(len(h),-1),axis=1).reshape(h.shape)
    shared=prob[:,:,1].sum(1)
    speed=prob.sum(2)@np.sqrt(clock_rule(2)[0])
    radius=np.abs(y).mean(1)
    phase=np.angle(y[:,:,1]*(y[:,:,0].conj()**m))
    coherent=np.abs(np.exp(1j*phase).mean(1))
    d=np.tanh(f)
    X=np.column_stack([np.ones(len(f)),2.*shared-1.,2.*(speed-1.125),
                       np.tanh(2.*(radius[:,0]-1.)),np.tanh(2.*(radius[:,1]-1.)),
                       2.*coherent-1.,np.tanh(abs(f[:,2])-abs(f[:,0])),
                       abs(d[:,2]-d[:,0]),2.*abs(d[:,0])-1.])
    return f,X

def transform(theta,f,X,temp=True):
    m=f.shape[1]
    r=X.shape[1]*m
    W=theta[:r].reshape(X.shape[1],m)
    logits=X@W
    t=np.exp(theta[r:]) if temp else np.ones(m)
    adj=f*t
    pos=-np.logaddexp(0.,-2.*adj)
    neg=-np.logaddexp(0.,2.*adj)
    return logits,adj,pos,neg

def predict(theta,f,X,temp=True):
    v,a,p,n=transform(theta,f,X,temp)
    return .5*(logsumexp(v+p,axis=1)-logsumexp(v+n,axis=1))

def objective(theta,f,X,r,temp,reg,regtemp):
    v,a,p,n=transform(theta,f,X,temp)
    t=.5*(1.+r[:,None])
    lp=logsumexp(v+p,axis=1,keepdims=True)
    ln=logsumexp(v+n,axis=1,keepdims=True)
    lv=logsumexp(v,axis=1,keepdims=True)
    loss=np.mean(lv-t*lp-(1.-t)*ln)
    pp=t*np.exp(v+p-lp)
    pn=(1.-t)*np.exp(v+n-ln)
    g=((X.T@(np.exp(v-lv)-pp-pn))/len(r)).ravel()
    l=len(g);penalty=np.full(len(theta),reg);penalty[l:]=regtemp
    if temp:
        d=np.tanh(a)
        g=np.r_[g,np.mean((pn*(1.+d)-pp*(1.-d))*a,axis=0)]
    return loss+.5*np.dot(theta,penalty*theta),g+penalty*theta

def fit(f,X,r,*,temp=True,reg=.00012,regtemp=.003):
    w=f.shape[1]*X.shape[1]
    size=w+(f.shape[1] if temp else 0)
    bounds=[(-3.,3.)]*w+[(-.35,.35)]*(size-w)
    ans=minimize(objective,np.zeros(size),args=(f,X,r,temp,reg,regtemp),
        jac=True,bounds=bounds,method='L-BFGS-B',
        options=dict(maxiter=400,ftol=1.e-13,gtol=1.e-9,maxls=50))
    if not ans.success or not np.isfinite(ans.x).all():
        raise ArithmeticError(str(ans.message))
    return ans.x

def blend(f,weight=.45,base=0):
    s=(1.-weight)*np.tanh(f[:,base])+weight*np.tanh(f[:,2])
    return np.arctanh(s)
