"""Check the prior's product contractions against explicit discrete integration.

This test replaces only the two local quadrature tables in an isolated call.
Conjugate sensor means and four phase angles integrate the needed mixed
moments exactly, including the off-diagonal common clock interaction.
"""
from common import np,save
from unittest.mock import patch
import gramaudit_sensor_prior as prior
from gramaudit_bound import D1,V1
from gramaudit_moments import AMP,SIG_LO,SIG_HI,exact_contrasts
from gramaudit_anti import clipped
from readrisk_core import context,response

SEED=3189690000


def check(m,K,la,key):
    rng=np.random.default_rng(key)
    n=13
    sig=rng.uniform(SIG_LO,SIG_HI,n)
    sig[:2]=[.019,.159]
    s=sig**2
    weight=rng.uniform(.3,1.,n)
    weight/=weight.sum()
    p=rng.uniform(.45,1.85,n)
    u=np.sqrt(p)
    obs=u+sig*(rng.normal(size=n)+1j*rng.normal(size=n))/np.sqrt(K)
    obs/=np.maximum(1.,abs(obs)/1.6)
    rate,slope=prior.spectral(K)
    C,H=exact_contrasts(K)[:2]
    eps=rng.exponential(size=(n,K-1))
    eps[:2]*=(np.array([.75,1.3])/(eps[:2]@rate))[:,None]
    h=eps@(slope*slope)
    d=eps@(rate*slope*slope)
    raw=s*(eps@rate)
    var=clipped(raw)
    a=np.tanh((abs(obs)**2-1.15)/.4)
    f=np.column_stack([np.ones(n),a,a*a])
    z=np.tanh(.8*np.log(var/.07**2))
    G=np.column_stack([np.ones(n),z,z*z])
    A={}
    for j in (0,1,2,3):
        A['A'+str(j)]=f*(abs(obs)**(2*j))[:,None]
        A['B'+str(j)]=f*((u*obs)**j).real[:,None]
        A['C'+str(j)]=A['A'+str(j)]*p[:,None]
        A['D'+str(j)]=A['A'+str(j)]*(u*obs.real)[:,None]
    b=s*d*(var==raw)/var**2
    V=dict(one=G,sensor=G*(s*h/var**2)[:,None],inverse=G/var[:,None],square=G/var[:,None]**2,
           drift=G*(C/var-b)[:,None],derivative=G*(.8*(1.-z*z)*b)[:,None])
    with patch.object(prior,'sensor',return_value=(sig,weight,V)):
        with patch.object(prior,'action',return_value=A):
            P,Q=prior.prior.__wrapped__(K,m,la)
    i,j,w,si,sj=np.meshgrid(np.arange(n),np.arange(n),np.arange(4),[1,-1],[1,-1],indexing='ij')
    i,j,w,si,sj=[r.ravel()for r in (i,j,w,si,sj)]
    mass=weight[i]*weight[j]/16.
    phase=np.exp(.5j*np.pi*w)
    x=np.column_stack([u[i],u[j]*phase])
    y=np.column_stack([obs[i].real+1j*obs[i].imag*si,
                       (obs[j].real+1j*obs[j].imag*sj)*phase])
    den=np.column_stack([var[i],var[j]])
    r=response(y,m)
    r0=response(x,m)
    F=context(y,den)
    scale=np.column_stack([s[i]*h[i],s[j]*h[j]])
    noise=((scale+la*H*D1)*abs(r/den)**2).sum(1)
    c=(r.conj()*1j*x*np.array([1.,m])/den).real
    noise+=la*H*V1*((c*c).sum(1)+c.prod(1))
    M=F.T@(F*(mass*noise)[:,None])
    co=(r.conj()*r0).real
    der=np.column_stack([b[i],b[j]])
    v=F*np.sum(co*(C/den-der),axis=1)[:,None]
    v[:,3:]+=.8*(1.-F[:,3:]**2)*der*co
    B=AMP/3.*(mass@v)
    discrepancy=lambda a,b:np.linalg.norm(a-b)/(1.e-15+np.linalg.norm(b))
    out=dict(m=m,K=K,la=la,seed=key,M=discrepancy(P,M),B=discrepancy(Q,B))
    assert max(out['M'],out['B'])<1.e-10,out
    return out


def main():
    rows=[]
    for m in (1,2,3):
        for K in (12,48,512):
            for i,la in enumerate((0.,.0003,.1,1.,8.64)):
                rows.append(check(m,K,la,SEED+1000*m+K+i))
    save('gramaudit_sensor_joint',rows)
    print('joint',max(q['M']for q in rows),max(q['B']for q in rows),flush=True)


if __name__=='__main__':main()
