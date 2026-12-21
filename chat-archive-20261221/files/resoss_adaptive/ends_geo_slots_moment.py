"""Reference formulas for matrix-valued conditional precision compression.

This dense implementation is for algebraic verification and small mixtures.
The prediction path can use just two scalar or 2x2 moment matrices when r=1.
The matrix weights may sum to less than one, as happens with tanh(L)/L.
"""
from common import np

def sym(x):
    return .5*(x+np.swapaxes(x,-1,-2))

def direct(S,D,prob,w):
    """Weighted resolvent G(w) for a finite distribution of SPD pairs."""
    return np.einsum('j,jab->ab',prob,np.linalg.inv(S+w*D))

def factor(S,D,prob):
    """Represent the resolvent as L' (I+w H)^-1 L for diagonal H."""
    if S.shape!=D.shape or S.ndim!=3 or len(S)!=len(prob)or np.min(prob)<0.:
        raise ValueError('Expected matching covariance stacks and weights.')
    L=np.linalg.inv(np.linalg.cholesky(S))
    H=sym(L@D@np.swapaxes(L,-1,-2))
    lam,U=np.linalg.eigh(H)
    if lam.min()<-1.e-12 or prob.sum()<=0.:raise ValueError('Nonpositive covariance or mass.')
    R=(np.swapaxes(U,-1,-2)@L)*np.sqrt(prob)[:,None,None]
    return np.maximum(lam,0.).ravel(),R.reshape(-1,S.shape[-1])

def evaluate(nodes,w):
    lam,L=nodes
    return L.T@(L/(1.+w*lam[:,None]))

def compress(S,D,prob,anchors):
    """Block Krylov compression at an even number of interpolation nodes."""
    if len(anchors)==0 or len(anchors)%2 or min(anchors)<0.:
        raise ValueError('Use 2r nonnegative anchors.')
    r=len(anchors)//2
    h,L=factor(S,D,prob)
    a=np.asarray(anchors)
    B=L/np.sqrt(np.prod(1.+h[:,None]*a,axis=1))[:,None]
    W=np.empty((len(B),0))
    Z=B
    for k in range(r):
        if k:
            Z=h[:,None]*Z
            # Reorthogonalize both times to protect near rank deficiency.
            for _ in range(2):Z-=W@(W.T@Z)
        U,s,_=np.linalg.svd(Z,full_matrices=False)
        good=s>1.e-12*max(1.,s.max())
        if not good.any():break
        Z=U[:,good]
        W=np.column_stack([W,Z])
    T=sym(W.T@(h[:,None]*W))
    d,V=np.linalg.eigh(T)
    d=np.maximum(d,0.)
    C=(V.T@(W.T@B))*np.sqrt(np.prod(1.+d[:,None]*a,axis=1))[:,None]
    return d,C

def raw_moments(S,D,a,b):
    """Unaveraged labels for learning P,Q by conditional regression."""
    L=np.linalg.inv(S+a*D)
    R=np.linalg.inv(S+b*D)
    return sym(L@S@R),sym(L@D@R)

def effective(P,Q,a,b):
    """Effective sensor and diffusion matrices for the one-block rule."""
    x=np.linalg.inv(P+b*Q)
    y=np.linalg.inv(P+a*Q)
    return sym(x@P@y),sym(x@Q@y)

def r1_eval(P,Q,a,b,w):
    return sym((P+a*Q)@np.linalg.solve(P+w*Q,P+b*Q))

def scalar_residual(S,D,p,a,b,w):
    s=S.ravel();d=D.ravel()
    h=s+w*d
    y=(s+a*d)*(s+b*d)
    z=p/(h*y)
    R=d[:,None]*s-s[:,None]*d
    return .5*(w-a)*(w-b)*(z@(R*R)@z)/np.dot(p,h/y)

def tanhc(x):
    return np.divide(np.tanh(x),x,out=np.ones_like(x),where=x!=0.)
