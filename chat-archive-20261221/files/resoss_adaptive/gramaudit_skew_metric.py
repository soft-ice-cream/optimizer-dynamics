"""Strictly positive Hermite tilt and independent analytic risk forecasts."""
from common import np
from gramaudit_skew_moments import power_basis,sym4
from gramaudit_phase_erm import mesh,decode
from gramaudit_phase_prior import standard
from coframe_system import stack,njit
from scipy.special import logsumexp

BASIS=np.vstack([np.pad(power_basis(k)[0],((0,0),(0,4-k)),constant_values=4)for k in (1,2,3,4)])
NAMES=('initial','pd4','joint','gauss','tanh','poly','cov','zero4')
ODD=('initial','pd4','joint','gauss')
EVEN=('tanh','poly','cov','zero4')

def pack_coeff(B,H1=None,H2=None,H3=None,H4=None):
    # Coefficients of H1:x + H2:(x^2-B) + H3:He3(x;B) + H4:He4(x;B).
    u=np.zeros(4)if H1 is None else H1.copy()
    v=np.zeros((4,4))if H2 is None else H2.copy()
    z=np.zeros((4,4,4))if H3 is None else H3
    t=np.zeros((4,4,4,4))if H4 is None else H4
    u-=3.*np.einsum('iab,ab->i',z,B)
    m=np.einsum('ijab,ab->ij',t,B)
    const=-np.sum(v*B)+3.*np.sum(m*B)
    v-=6.*m
    parts=[np.array([const])]
    for k,x in enumerate((u,v,z,t),1):
        ids=power_basis(k)[1]
        parts.append(np.bincount(ids.ravel(),weights=x.ravel()))
    return np.concatenate(parts)

@njit
def _poly(X,P,terms):
    out=np.empty((len(X),len(P)))
    x=np.ones(5)
    for i in range(len(X)):
        for k in range(4):x[k]=X[i,k]
        for k in range(len(P)):out[i,k]=P[k,0]
        for j in range(len(terms)):
            u=x[terms[j,0]]*x[terms[j,1]]*x[terms[j,2]]*x[terms[j,3]]
            for k in range(len(P)):
                out[i,k]+=P[k,j+1]*u
    return out

def polys(X,P):
    shape=X.shape[:-1]
    x=np.ascontiguousarray(X.reshape(-1,4))
    return _poly(x,P,BASIS).reshape(*shape,len(P))

def table_for(d,B):
    a=d['A']
    T2=np.einsum('iab,jcd,ac,bd->ij',a,a,B,B)
    T4=sym4(np.einsum('ija,klb,ab->ijkl',a,a,B))
    var=6.*np.sum(T2*B)
    K=d['c4']/24.
    P=np.stack([pack_coeff(B,H3=a),
                pack_coeff(B,H2=d['R2']),pack_coeff(B,H4=d['R4']),pack_coeff(B,H4=K),
                pack_coeff(B,H2=-9.*T2,H4=K-4.5*T4)])
    return P,var

def prepared(meta,d,rate=72.,radius=9.5):
    b=meta['b']
    B=np.linalg.inv(np.eye(4)+np.outer(b,b))
    P,var=table_for(d,np.eye(4))
    J,v=table_for(d,B)
    assert abs(var-d['vs'])<1.e-10
    rot,center,prior=mesh(meta,rate=rate,radius=radius)
    w=np.zeros(1)if len(prior)==1 else np.linspace(-radius,radius,len(prior))
    a,A=decode(d['q']['joint_micro'],4)
    H=np.eye(4)+A
    u=np.linalg.solve(H,a)
    z=np.linalg.cholesky(H)
    return dict(B=B,P=P[:4].copy(),J=J,v=v,rot=rot,center=center,prior=prior,w=w,
                joint=u,R=z,logR=np.log(np.diag(z)).sum(),logC=np.linalg.slogdet(d['W'])[1])

def expansions(x,aux):
    s,r2,r4,T4,r=polys(x,aux['J']).T
    true=.5*(s*s-aux['v'])+r
    return dict(gauss=s,tanh=true,poly=r2+r4,cov=r4,zero4=T4)

def forecasts(d,aux):
    x,w=standard(7)
    G=x@np.linalg.cholesky(aux['B']).T
    control=expansions(G,aux)
    c=control['gauss']
    control.update(initial=c+G@d['mu'],joint=c,pd4=c)
    out={}
    for k in NAMES:
        y=control[k]
        if abs(w@y)>1.e-10:raise ArithmeticError('Nonzero control expectation')
        out[k]=.5*(w@(y*y))
    assert abs(2.*out['gauss']-aux['v'])<1.e-10
    return out

def controls(meta,d,aux,G,w):
    x=(G+w[:,None]*meta['b'])@aux['B']
    y=expansions(x,aux)
    s=y['gauss']
    y.update(initial=s+x@d['mu'],joint=s,pd4=s)
    return np.column_stack([y[k]for k in NAMES])

def logfactor(U,v):
    return np.log1p(U+.5*U*U)-np.log1p(.5*v)

def factors(X,d,P,check=False):
    part=polys(X,P)
    s=part[...,0]
    r2=part[...,1]
    r4=part[...,2]
    q=part[...,3]
    z=d['vs']
    a=d['v2']
    b=d['v4']
    c=24.*np.square(d['R4']-d['c4']/24.).sum()
    values=dict(poly=logfactor(s,z),cov=logfactor(s+r2,z+a),edge=logfactor(s+r2+r4,z+a+b),
                zero4=logfactor(s+r2+r4-q,z+a+c),tanh=np.log(2.)-np.logaddexp(0.,-2.*s))
    if check:values['tanh15']=np.log1p(np.tanh(np.clip(s,-15.,15.)))
    return values

def gains(meta,d,aux,end,check=False,batch=64):
    """Log density of the corrected model minus each baseline, no clipping."""
    rows=[]
    diagnoses=[]
    prior=aux['prior']
    norm=lambda x:np.sum(x*x,axis=-1)
    for j in range(0,len(end),batch):
        y=end[j:j+batch]
        x=(stack(y[:,None]*aux['rot'])-aux['center'])@meta['W'].T
        shift=x-d['mu']
        raw=(shift-aux['w'][None,:,None]*d['delta'])@d['W'].T
        base=prior+aux['logC']-.5*norm(raw)
        full=factors(raw,d,aux['P'],check)
        scores={k:logsumexp(base+t,axis=1)for k,t in full.items()}
        scores['gauss']=logsumexp(base,axis=1)
        scores['initial']=logsumexp(prior-.5*norm(x),axis=1)
        scores['pd4']=logsumexp(prior+aux['logC']-.5*norm(shift@d['W'].T),axis=1)
        scores['joint']=logsumexp(prior+aux['logR']-.5*norm((x-aux['joint'])@aux['R']),axis=1)
        vals=np.column_stack([scores['edge']-scores[k]for k in NAMES])
        rows.append(vals)
        if check:
            diagnoses.append(np.column_stack([scores['tanh15']-scores['tanh'],
                    scores['gauss']-scores['pd4'],scores['joint']-scores['pd4']]))
    return (np.concatenate(rows),np.concatenate(diagnoses))if check else np.concatenate(rows)
