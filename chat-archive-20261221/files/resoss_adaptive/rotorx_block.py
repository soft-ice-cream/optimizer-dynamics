"""Optimal vector of labels with a shared cross-band noise law.

No common gain, angular diffusion, drift, or within-order covariance is
required across a calibration block. Only the two cross-order second
moments must agree. All code here consumes measurements, not trajectories.
"""
from rotorx_improper import *

def cross_size(p,h):
    a,b=np.asarray(p['noise']+p['improper']).T
    return (h-abs(a))*(h-abs(b))/(1.+(a==b))
def second_kernel(p,u,h):
    out=[]
    for col,links in (('proper','noise'),('pseudo','improper')):
        z=np.asarray(p[col]@u).ravel()
        a,b=np.asarray(p[links]).T
        K=np.zeros((2*h-1,2*h-1))
        K[a+h-1,b+h-1]=z
        out.append(.5*(K+K.T))
    return np.array(out)
@lru_cache(None)
def base(m,h=H,mode='arbitrary',order=1):
    p=layout(m,h,mode,order)
    S=p['signal'];d=p['df'];f=p['f']
    counts=S@d
    w0=d*(S.T@(f/counts))
    B=sparse.vstack([p['proper'],p['pseudo']],format='csr')
    T=B.multiply((1./np.sqrt(cross_size(p,h)))[:,None]).tocsr()
    # P is the weighted projection into the null space of S.
    dt=T.T.multiply(d[:,None]).tocsr()
    normal=(S@dt).multiply((1./counts)[:,None])
    t=dt-(S.T@normal).multiply(d[:,None])
    PT=t.tocsr()
    K=(T@PT).toarray()
    if abs(K-K.T).max()>1.e-9 or np.max(abs((S@PT).data),initial=0.)>1.e-9:
        raise ArithmeticError('orthogonality')
    v=T@w0
    return dict(p=p,w0=w0,R0=np.sum(w0*w0/d),T=T,PT=PT,K=K,v=v)
@lru_cache(None)
def joint(m,g,h=H,mode='arbitrary',order=1):
    if not isinstance(g,int)or g<2:raise ValueError('need two independent records')
    z=base(m,h,mode,order)
    K,v,T,PT,p=(z[k]for k in ('K','v','T','PT','p'))
    y=np.linalg.solve(K+(g-1)*np.eye(len(K)),v)
    w=z['w0']-PT@y
    R=z['R0']+v@y
    check=np.sum(w*w/p['df'])+np.sum((T@w)**2)/(g-1.)
    if abs(R-check)>1.e-9 or abs(p['signal']@w-p['f']).max()>1.e-9:
        raise ArithmeticError('block constraints')
    W0=map_matrix(p,h,z['w0']);W=map_matrix(p,h,w)
    K0=second_kernel(p,z['w0'],h);K1=second_kernel(p,w,h)
    return dict(w0=z['w0'],w=w,R=R,R0=z['R0'],W0=W0,W=W,K0=K0,K=K1)
def spatial_factor(covx,covy):
    return .5*np.sum(abs(covx)**2)*np.sum(abs(covy)**2)
def lower(m,g,d,covx,covy,h=H,mode='arbitrary',order=1):
    sol=joint(m,g,h,mode,order)
    if len(d)!=g:raise ValueError('weights must match block size')
    mean=np.mean(d)
    return spatial_factor(covx,covy)*(sol['R0']*np.sum((d-mean)**2)+sol['R']*g*mean*mean)
@lru_cache(None)
def lag_basis(h):
    a=np.arange(h)
    lag=(a[:,None]-a[None,:]).ravel()
    z=np.eye(2*h-1)[h-1+lag]
    return z/z.sum(0)
def dyads(x,y):
    n,h,p=x.shape;r=y.shape[2]
    # Space is flattened, preserving every sensor pair.
    def product(z):
        q=(x.transpose(0,2,1)[:,:,None,:,None]*z.transpose(0,2,1)[:,None,:,None,:])
        q=q.reshape(n,p*r,h*h)@lag_basis(h)
        return np.concatenate([q.real,q.imag],axis=1)
    return np.stack([product(y.conj()),product(y)],axis=1)
def groups(a,g):
    if len(a)%g:raise ValueError((len(a),g))
    return a.reshape(len(a)//g,g,*a.shape[1:])
def repeated(a,g):
    return np.repeat(a,g,axis=0)
def quadratic(X,K,Y=None):
    if Y is None:Y=X
    if X.ndim!=4 or X.shape[1]!=2:raise ValueError('complex dyads')
    return np.einsum('nijk,nijk->n',X@K,Y)
def corrections(A,K,g,detail=False):
    average=groups(A,g).mean(1)
    plug=quadratic(average,K)
    diag=quadratic(A,K)
    same=groups(diag,g).mean(1)
    U=(g*plug-same)/(g-1.)
    out=dict(u=repeated(U,g))
    if not detail:return out
    out['plugin']=repeated(plug,g)
    out['self']=diag
    mid=quadratic(A,K,repeated(average,g))
    other=(g*mid-diag)/(g-1.)
    out['other']=other
    if g>2:
        leave=(g*out['u']-2.*other)/(g-2.)
        out['loo']=leave
        out['orthogonal']=2.*other-leave
    return out
def evaluate_block(X,Y,A,design,g,details=False):
    t0=apply(X,Y,design['W0'])
    tg=apply(X,Y,design['W'])
    correction=corrections(A,design['K'],g,details)
    mean=repeated(groups(tg-t0,g).mean(1),g)
    out=dict(optimal=t0+mean-correction['u'])
    if details:
        out.update({'fixed_'+k:tg-v for k,v in correction.items()})
        out.update({'signal_'+k:t0-v for k,v in corrections(A,design['K0'],g,True).items()})
        out.update(raw_signal=t0,raw_fixed=tg,group_adjustment=mean)
    return out
def labels(x,y,m,g,center=(0.,0.),mode='arbitrary',order=1,details=False):
    if x.shape[:2]!=y.shape[:2]or not all(np.iscomplexobj(v)and np.isfinite(v).all()for v in (x,y)):
        raise ValueError('complex records')
    X=features(x,center[0]);Y=features(y,center[1]);A=dyads(x,y)
    return evaluate_block(X,Y,A,joint(m,g,x.shape[1],mode,order),g,details)
def table():
    out=[]
    for n,m in ((1,2),(1,3),(1,4),(2,3),(3,4)):
        h=max(H,2*(m+n)+2)
        for mode in ('point','arbitrary','window'):
            previous=np.inf
            for g in (2,3,4,8,16,32,50,100,1000):
                z=joint(m,g,h,mode,n)
                if not z['R0']-1.e-10<=z['R']<=previous+1.e-10:raise ArithmeticError('nesting')
                previous=z['R']
                out.append(dict(order=n,m=m,H=h,mode=mode,g=g,group=z['R'],centered=z['R0'],
                                individual=z['R0']+(z['R']-z['R0'])/g,ratio=z['R']/z['R0']))
        layout.cache_clear();base.cache_clear();joint.cache_clear()
    write('block_bound',out)
if __name__=='__main__':table()
