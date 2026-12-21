"""Best single fixed direction on the first DCT mode at small c.

All other modes, initial state and sensor scales are revealed to the
hypothetical readout. This calculation is about the limiting experiment.
"""
from common import np,save,ci
from math import pi
from mixture_limit import V0
from mixture_limit_coefficients import exact
from ends_audit_direct import LO,HI
A=1./pi**2
D2=8.*A**2
WEIGHTS=np.array([1.5*D2*A**4,.5*D2*A*A*(1./90.-A*A),.5*A*A*(17./20160.-D2*A*A)])

def sample(m,n,seed):
    # Mixture importance proposal over the two inverse sensor scales.
    rng=np.random.default_rng(seed)
    radii=np.sqrt(rng.uniform(.45,1.85,(n,2)))
    angle=rng.uniform(-np.pi,np.pi,n)
    sig=rng.uniform(LO,HI,(n,2))
    active=rng.integers(0,2,n)
    p=rng.uniform(size=n)
    sig[np.arange(n),active]=(LO**(-9)*(1.-p)+HI**(-9)*p)**(-1./9.)
    ratio=2.*(LO**(-9)-HI**(-9))/(9.*(HI-LO)*(sig**(-10)).sum(1))
    return radii,angle,sig,ratio

def tensor(m,radii,angle,sig):
    r1,r2=radii.T
    y=np.column_stack([m*r1**(m-1)*r2,r1**m])*2.**(-.5*(m+1))/sig
    R=np.column_stack([np.sin(angle)[:,None]*y*np.array([-1.,1.]),np.cos(angle)[:,None]*y])
    a,b=(radii*np.array([1.,m])/sig).T
    n=len(angle)
    C=np.zeros((n,4,4,4))
    C[:,0,0,0]=C[:,0,2,2]=1./sig[:,0]**2
    C[:,1,1,1]=C[:,1,3,3]=1./sig[:,1]**2
    C[:,2,2,2]=a*a;C[:,2,3,3]=b*b
    C[:,2,2,3]=C[:,2,3,2]=.5*a*b
    C[:,3,2,3]=C[:,3,3,2]=a*b
    moment=lambda x,y,p:(y**(p+1)-x**(p+1))/((p+1)*(y-x))
    var=moment(.18,.75,2)*moment(.055,.22,2)-(.465*.1375)**2
    h=moment(.5,1.75,4)
    W=np.array([var,var,h-V0**2,.25*h])
    T=np.einsum('t,nta,ntbc->nabc',W,np.einsum('ntab,nb->nta',C,R),C)
    return R,T

def evaluate(m,n,seed):
    radii,angle,sig,weight=sample(m,n,seed)
    R,T=tensor(m,radii,angle,sig)
    e=R/np.linalg.norm(R,axis=1,keepdims=True)
    S=(T+T.transpose(0,2,3,1)+T.transpose(0,3,1,2))/3.
    raw=np.sum(T*T,axis=(1,2,3))
    sym=np.sum(S*S,axis=(1,2,3))
    # Tensor energy retained when only the normalized R direction is visible.
    only=np.einsum('nabc,na->nbc',T,e)
    pair=np.einsum('nabc,nb,nc->na',T,e,e)
    cube=np.einsum('na,na->n',pair,e)
    diff=np.column_stack([sym-cube**2,
          raw-np.sum(only**2,axis=(1,2)),raw-np.sum(pair**2,axis=1)])
    assert np.min(diff/np.maximum(raw[:,None],1.e-30))>-1.e-12
    total=(691.*sym+19.*raw)/53222400.
    lost=diff@WEIGHTS
    assert np.min(lost/total)>-1.e-12 and np.max(lost/total)<1.+1.e-12
    # Rotate radial and tangential planes separately to align each first
    # basis vector with its own GLS direction in the c -> 0 limit.
    q=np.zeros((n,4,4))
    for i,j in ((0,0),(1,2)):
        u=R[:,j:j+2]
        u=u/np.linalg.norm(u,axis=1,keepdims=True)
        q[:,i,j:j+2]=u
        q[:,i+2,j:j+2]=u[:,::-1]*np.array([-1.,1.])
    rot=np.einsum('nia,nabc->nibc',q,T)
    rot=np.einsum('njb,nibc->nijc',q,rot)
    rot=np.einsum('nkc,nijc->nijk',q,rot)
    ss=(rot+rot.transpose(0,2,3,1)+rot.transpose(0,3,1,2))/3.
    extra=[]
    for mask in ([1,1,0,0],[1,1,1,0],[1,1,0,1]):
        m=np.array(mask,dtype=bool)
        pair=m[None,:,None]&m[None,None,:]
        first=m[:,None,None]
        val=(WEIGHTS[0]*np.sum(ss[:,~(first&pair)]**2,axis=1)
           +WEIGHTS[1]*np.sum(rot[:,~m]**2,axis=(1,2,3))
           +WEIGHTS[2]*np.sum(rot[:,:,~pair[0]]**2,axis=(1,2)))
        extra.append(val)
    return np.mean(np.column_stack([total,lost,diff*WEIGHTS,*extra])*weight[:,None],axis=0)

def run():
    rows=[];summary=[]
    keys=('total','lost','cube','first','pair','split','radial_pair','tangent_pair')
    for m in (1,2,3):
        vals=[]
        for u in range(32):
            seed=2524000000+1000*m+10*u
            v=evaluate(m,16384,seed)
            vals.append(v)
            rows.append(dict(m=m,u=u,seed=seed,n=16384,**dict(zip(keys,v))))
        v=np.array(vals)
        norm=float(exact(m)['linear'])
        for k,x in zip(keys,v.T):
            a,b,c=ci(x/norm)
            summary.append(dict(m=m,key=k,norm=norm,ratio=a,lo=b,hi=c))
            print(m,k,a,b,c)
    save('ends_audit_compression',rows)
    save('ends_audit_compression_summary',summary)
if __name__=='__main__':run()
