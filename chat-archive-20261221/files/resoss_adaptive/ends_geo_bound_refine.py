"""Small score correction fitted on independent planted-posterior labels."""
from common import np
from ends_geo_study import predict as estimate
from ends_geo_wick import predict as wick
from ends_geo_bound_moments import coefficients

def inputs(y,m,tau):
    # All four estimates are observation-only functions, and their settings
    # are fixed before using any fitted correction or evaluation labels.
    a=estimate('local',y,m,tau)
    b=estimate('implicit',y,m,tau)
    c=estimate('layer',y,m,tau)
    d=wick(y,m,tau)
    long=tau*y.shape[1]>1.01
    f=np.clip(b if long else a,-10.,10.)
    alt=a if long else b
    s,w,_=coefficients(f)
    g=(1.-s*s)*f
    X=np.column_stack([np.tanh(alt)-s,np.tanh(d)-s,np.tanh(c)-s,
                       g,g*f*f/(1.+f*f)])
    return f,X

def fit(f,X,r,mass):
    """Weighted least squares with one fixed diagonal regularizer."""
    s,a,_=coefficients(f)
    h=mass*a
    A=(X.T*h)@X
    b=X.T@(h*(r-s))
    reg=.05*np.diag(A)+1.e-4*np.dot(h,s*s)+1.e-14
    return np.linalg.solve(A+np.diag(reg),b)

def apply(f,X,beta):
    _,a,_=coefficients(f)
    d=1.5*np.tanh(2.*a*(X@beta)/1.5)
    return d/(2.*a),f+d

def predict(y,m,tau,beta):
    return apply(*inputs(y,m,tau),np.asarray(beta))[1]
