"""Direct impulses, complex derivatives and a clock-blind observable witness."""
from common import *
from period_core import S,quadrature
from counterexample_zero import case,reference

def impulse(c,tau,gamma,temp,sigma):
    K=len(c);eps=tau/K
    h=eps/S
    a=np.exp(-2.*gamma*h)
    b=np.sqrt(temp*(1.-a*a))
    q=np.zeros(K*S,dtype=complex);p=q.copy()
    xx=np.zeros((K,2,K*S),dtype=complex)
    w=quadrature(1)[0]
    delta=1.e-24
    for s,u in enumerate(c.ravel()):
        k,j=divmod(s,S)
        xx[k]+=w[:,j,None]*q[None]
        pm=a*(p-1j*delta*h*(.5 if s==0 else 1.)*q)
        pm[s]+=b
        theta=2.*np.pi/S+np.sqrt(h)*u
        ca=np.cos(theta);sa=np.sin(theta)
        q,p=ca*q+sa*pm,ca*pm-sa*q
    V=xx.real.reshape(2*K,-1);U=xx.imag.reshape(2*K,-1)/delta
    N=V@V.T+sigma**2*np.eye(2*K)
    W=U@V.T
    T=W+W.T
    A=np.linalg.solve(N,T);Z=np.linalg.solve(N,W)
    info=np.trace(A@A)
    moment=2.*np.trace(np.linalg.solve(N,U@U.T)+Z@Z)
    k=np.arange(K)
    B=np.kron(np.minimum(k[:,None],k[None,:])*(k[:,None]-k[None,:]),
              np.array([[0.,-.5],[.5,0.]]))*gamma*temp*eps**2
    deriv=(T*B).sum()
    var=np.trace(B.T@N@B@N)
    return info,moment,deriv,var

def main():
    rows=[]
    for K in [8,16,32,64,128]:
        tau=.1/K**2
        for i in range(8):
            seed=1862000000+100*K+i
            d=case(1,K,seed)
            it,ld,a,b=impulse(d[8][0,:,0,:],tau,d[3][0,0],d[2][0,0],d[6][0,0])
            x,y=reference(d,tau)
            err=max(abs(x[0]/it-1.),abs(y[0]/ld-1.))
            assert err<1.e-8,err
            rows.append(dict(K=K,seed=seed,tau=tau,info=it,second=ld,dedtheta=a,variance=b,err=err))
        def avg(key):return np.mean([r[key] for r in rows if r['K']==K])
        print(K,avg('dedtheta')**2/(avg('variance')*avg('info')),max(r['err'] for r in rows),flush=True)
    save('counterexample_zero_check',rows)
if __name__=='__main__':main()
