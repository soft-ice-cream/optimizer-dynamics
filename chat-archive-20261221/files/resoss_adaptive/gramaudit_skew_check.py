"""Independent directional finite differences and density normalization."""
from common import np,save
from gramaudit_skew_metric import (prepared,table_for,expansions,polys,factors,forecasts,gains,
                                  standard,NAMES)
from gramaudit_skew_moments import source
from gramaudit_phase_compact import compact
from gramaudit_phase_micro import variations
from coframe_system import stack,draws,physical,S
from numpy.polynomial.hermite_e import hermegauss

BASE=3182800000

def magnitude(x):
    return np.max(abs(x))

def deriv(meta,d,r):
    spec=meta['d']
    N=spec.K*S
    K=spec.K
    assert K<=8 and spec.nu==0.
    q=compact(meta,True)
    # Direct one-column polarizations use the unrestricted microstep
    # variation code, not the adjoint contraction of the skew algorithm.
    r0=r@d['W']
    axis=np.einsum('j,kji->ki',r0,q['coef'][:,:,:2])
    phi=axis.reshape(K,S,2).transpose(0,2,1)
    eye=np.eye(2*N).reshape(2*N,K,2,S)
    c=np.zeros((2*N,K,S))
    q1=variations(meta,eye+phi,c)[2]
    q2=variations(meta,eye-phi,c)[2]
    W=r0@meta['W']
    x=(q1-q2)@W/4.
    def endpoint(a):
        z=physical(meta['a']['z'],meta['a']['t'],a*phi[None],c[:1],spec,False)['end']
        return W@(stack(z)[0]-meta['center'])
    cubic=lambda h:(endpoint(2*h)-2.*endpoint(h)+2.*endpoint(-h)-endpoint(-2*h))/(12.*h**3)
    squared=lambda h:(endpoint(h)+endpoint(-h)-2.*endpoint(0.))/(2.*h*h)
    t=lambda fn,h:(4.*fn(h)-fn(2*h))/3.
    k3=6.*t(squared,.01)
    k4=24.*t(cubic,.02)+48.*(x@x)
    diff3=abs(np.einsum('ijk,i,j,k',d['c3'],r,r,r)-k3)
    diff4=abs(np.einsum('ijkl,i,j,k,l',d['c4'],r,r,r,r)-k4)
    return diff3,diff4

def reference(x,B,d):
    # Fully expanded Gaussian Hermite polynomials at covariance B.
    XX=x[:,:,None]*x[:,None,:]
    T=x[:,None,None,:]*XX[:,:,:,None]
    v2=XX-B
    v3=T-(np.einsum('ni,jk->nijk',x,B)+np.einsum('nj,ik->nijk',x,B)+np.einsum('nk,ij->nijk',x,B))
    v4=np.einsum('nij,nkl->nijkl',XX,XX)
    for u,v in (('ij','kl'),('ik','jl'),('il','jk')):
        v4+=np.einsum(u+','+v+'->ijkl',B,B)[None]
        v4-=np.einsum('n'+u+','+v+'->nijkl',XX,B)
        v4-=np.einsum(u+',n'+v+'->nijkl',B,XX)
    return np.column_stack([np.einsum('nijk,ijk->n',v3,d['A']),
                            np.einsum('nij,ij->n',v2,d['R2']),
                            np.einsum('nijkl,ijkl->n',v4,d['R4']),
                            np.einsum('nijkl,ijkl->n',v4,d['c4']/24.)])

def check(K,scenario,i):
    m,d,_=source(K,scenario)
    a=prepared(m,d)
    p=forecasts(d,a)
    seed=BASE+10*i
    g=np.random.default_rng(seed)
    diff3=diff4=0.
    if scenario=='none'and K<=8:
        for j in range(3):
            r=g.normal(size=4)
            x,y=deriv(m,d,r/np.linalg.norm(r))
            diff3=max(diff3,x)
            diff4=max(diff4,y)
    G,w=standard(7)
    weights=factors(G,d,a['P'],True)
    normalized=max(abs(w@np.exp(q)-1.)for q in weights.values())
    data=g.normal(size=(28,4))
    coeff=magnitude(polys(data,a['P'])-reference(data,np.eye(4),d))
    B=a['B']
    coeff=max(coeff,magnitude(polys(data,a['J'])[:,:4]-reference(data,B,d)))
    q,v=hermegauss(7)
    p0=m['b']/np.sqrt(1.+m['b']@m['b'])
    z=data[:,None,:]+p0*q[None,:,None]
    T=polys(z,a['P'])
    S,R2,R4,Q=(T[:,:,k]for k in range(4))
    mean=lambda x:x@(v/np.sqrt(2.*np.pi))
    h=expansions(data,a)
    proj=max(magnitude(mean(S)-h['gauss']),magnitude(mean(.5*(S*S-d['vs'])+R2+R4)-h['tanh']),
             magnitude(mean(R2+R4)-h['poly']),magnitude(mean(R4)-h['cov']),magnitude(mean(Q)-h['zero4']))
    e,c=draws(31,m['d'],seed+1)
    y=physical(m['a']['z'].repeat(31,0),m['a']['t'].repeat(31,0),e,c,m['d'],False)['end']
    gains0,extra=gains(m,d,a,y,True)
    fine=prepared(m,d,rate=180.,radius=12.)
    grid=magnitude(gains0-gains(m,d,fine,y))
    clip=magnitude(extra[:,0])
    row=dict(K=K,scenario=scenario,seed=seed,normalization=normalized,packed=coeff,
             projected=proj,d3=diff3,d4=diff4,cumulants=d['check'],condition=d['condition'],
             mesh=grid,clip=clip,**{'gain_'+k:x for k,x in p.items()})
    print(K,scenario,diff3,diff4,normalized,coeff,proj,grid,clip,flush=True)
    assert max(normalized,coeff,proj,grid)<1.e-9
    assert max(diff3,diff4)<2.e-6
    return row

if __name__=='__main__':
    rows=[check(K,z,i)for i,(K,z)in enumerate((K,z)for K in (2,8,32,128)for z in ('none','finite'))]
    save('gramaudit_skew_check',rows)
