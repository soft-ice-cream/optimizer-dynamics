"""Counterexample: a single observed displacement with small timing jitter at one sample."""
from common import *
def alias(t,r=1.,P=16):
    # Average exact real signals over a quadrature of two initial angles and two equiprobable jitter signs.
    a,b=np.meshgrid(np.arange(17),np.arange(17),indexing='ij')
    A=r*np.exp(2j*np.pi*a.ravel()/17);B=.95*np.exp(2j*np.pi*b.ravel()/17)
    carrier=np.exp(2j*np.pi*np.arange(P)[:,None]*np.array([1,2])/P)
    origin=np.sqrt(2.)*(A[:,None]*carrier[:,0]+B[:,None]*carrier[:,1]).real
    calc=[];formula=[]
    for sign in (-1,1):
        Y=origin.copy()
        Y[:,0]+=np.sqrt(2.)*((np.exp(1j*sign*t)-1)*A).real
        x,y=(np.sqrt(2.)/P*(Y@carrier.conj())).T
        calc.append((x.conj()**4*y*y).mean())
        d=np.expm1(1j*sign*t)/P
        u=d.conjugate()
        formula.append(r**6*d**3*(4*(1+u)**3+12*u*(1+u)**2+4*u*u*(1+u)))
    return np.mean(calc),np.mean(formula)
def run():
    rows=[]
    for P in (8,16,32):
        for r in (.8,1.2):
            for t in (.2,.1,.05,.025):
                actual,theory=alias(t,r,P)
                coefficient=6*r**6*(P-4)/P**4
                z=abs(actual-theory)
                assert z<3.e-14
                rows.append(dict(samples=P,r=r,t=t,epsilon=t*t,actual=actual.real,formula=theory.real,
                    error=z,scaled=actual.real/t**4,coefficient=coefficient,rel=abs(actual.real/t**4/coefficient-1)))
    assert max(r['rel'] for r in rows if r['t']==.025)<.002
    save('sensor_alias',rows)
    print(max(r['error'] for r in rows),max(r['rel'] for r in rows if r['t']==.025))
if __name__=='__main__':run()
