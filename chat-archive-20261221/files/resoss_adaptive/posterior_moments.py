"""Supervise bounded-parameter posterior moments with resonant physical scores."""
from common import *
from functools import lru_cache
def polynomials(t,k):
    P=np.polynomial.legendre.legvander(t,k)
    j=np.arange(1,k+1)
    Q=(P[...,:-1]-np.asarray(t)[...,None]*P[...,1:])/(j+1.)
    return P[...,1:],Q
@lru_cache(None)
def gram(k):
    x,w=np.polynomial.legendre.leggauss(k+2)
    P,Q=polynomials(x,k)
    D=1./(2.*np.arange(1,k+1)+1.)
    assert np.max(abs(P.T@(w[:,None]*.5*P)-np.diag(D)))<1.e-11
    return D,Q.T@(w[:,None]*.5*Q)
def moments(t,score,energy,amp,degree,order=6,scale=1.):
    # For absent labels return the usual maximum likelihood statistic.
    if score is None:return polynomials(t,degree)[0]
    if order<degree:raise ValueError('Need enough Legendre test functions')
    P,Q=polynomials(t,order)
    D,C=gram(order)
    rhs=(Q*(amp*score)[:,None]-P)
    system=np.diag(D)+np.asarray(energy)[...,None,None]*(amp*amp)*C
    c=np.linalg.solve(system,rhs[...,None])[...,0]
    return P[:,:degree]+scale*c[:,:degree]*D[:degree]
def supervise(data,key):
    tokens=key.split(':')
    degree=int(tokens[0][3:])
    amp=float(data['amp'])
    t=data['theta']/amp
    if len(tokens)==1:return polynomials(t,degree)[0]
    from posterior_gate import cross_mean
    score=data[tokens[1]]/data['jac']
    if len(tokens)<3 or tokens[2]=='prior':energy=data['energy']
    elif tokens[2]=='global':energy=cross_mean(score**2)
    elif tokens[2]=='full':energy=0.
    else:raise KeyError(key)
    return moments(t,score,energy,amp,degree,max(degree,6))
def test():
    rows=[]
    for k in (1,2,4,6):
        x,w=np.polynomial.legendre.leggauss(80)
        for y in (-1.,.2,1.4):
            sig=.53
            score=(y-.8*x)/sig**2
            rho=w*np.exp(-.5*(y-.8*x)**2/sig**2)
            rho/=rho.sum()
            P=polynomials(x,k)[0]
            for M in (0.,1./sig**2,20.):
                out=moments(x,score,M,.8,k,6)
                err=abs(rho@(P-out)).max()
                rows.append(dict(k=k,y=y,M=M,error=err))
    assert max(v['error']for v in rows)<1.e-10
    save('posterior_moment_check',rows)
    print(max(v['error']for v in rows))
if __name__=='__main__':test()
