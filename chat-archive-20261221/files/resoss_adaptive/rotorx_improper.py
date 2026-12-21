"""Observed covariance labels robust to finite cross pseudo-covariance.

For arbitrary cross pseudo-covariance no L2 label can be unbiased on the
entire model. The mixed fourth Hermite coefficients would have to erase
the signed overlap length, which controls the derivative in the angular
covariance. Add all compatible lags when searching for partial remedies.
"""
from rotorx_resistance import *
import scipy.sparse as sparse
from scipy.sparse.linalg import lsqr

def extent(l,k,d,h):
    return max(0,-l,-d,-d-k),h-max(0,l,d,d+k)
def pair(a,b):
    return min(a,b),max(a,b)
@lru_cache(None)
def layout(m,h=H,mode='arbitrary',order=1):
    if not 1<=order<m or not int(m)==m or not int(order)==order:
        raise ValueError('order ratio')
    if h<2*m+2*order+1+int(mode!='point'):raise ValueError('record too short')
    groups={};noise={};improper={}
    rows=[];idx=[]
    for l in range(1-h,h):
        for k in range(1-h,l+1):
            if l==k and k<0:continue # simultaneous reversal
            for d in range(1-h,h):
                a,b=extent(l,k,d,h)
                if b<=a:continue
                g=physical_group(l,k,d,m,mode,order)
                if g is None:continue
                primary=pair(l-k-d,-d)
                secondary=pair(l-d,-d-k)
                rows.append((l,k,d,a,b))
                idx.append((groups.setdefault((l,*g),len(groups)),noise.setdefault(primary,len(noise)),
                            improper.setdefault(secondary,len(improper))))
    R=np.asarray(rows);loc=np.asarray(idx)
    l,k,d,a,b=R.T
    multiplicity=b-a
    df=multiplicity/(1.+((l==0)&(k==0))) # real Wick energy pairs have twice the variance
    def matrix(ix,size):
        return sparse.csr_matrix((np.ones(len(R)),(ix,np.arange(len(R)))),shape=(size,len(R)))
    signal=matrix(loc[:,0],len(groups))
    proper=matrix(loc[:,1],len(noise))
    pseudo=matrix(loc[:,2],len(improper))
    size=np.max(abs(np.array(list(improper))),axis=1)
    goal=np.zeros(len(groups))
    for s in (1,-1):
        g=physical_group(2*m,2*order,s-2*order,m,mode,order)
        goal[groups[2*m,*g]]=s
    return dict(rows=R,signal=signal,proper=proper,pseudo=pseudo,length=size,f=goal,df=df,
                groups=tuple(groups),noise=tuple(noise),improper=tuple(improper))
def linear(panel,memory):
    if not isinstance(memory,int)or memory< -1:raise ValueError(memory)
    A=sparse.vstack([panel['signal'],panel['proper'],panel['pseudo'][panel['length']<=memory]],format='csr')
    f=np.pad(panel['f'],(0,A.shape[0]-len(panel['f'])))
    return A,f
def solve(panel,memory):
    A,f=linear(panel,memory)
    scale=np.sqrt(panel['df'])
    B=A.multiply(scale[None,:]).tocsr()
    w,info,it,err,err2,norm,cond,*_=lsqr(B,f,atol=1.e-13,btol=1.e-13,iter_lim=8000,conlim=1.e14)
    if info not in (1,2):raise ArithmeticError((memory,info,it,err))
    u=w*scale
    res=f-A@u
    residual=np.linalg.norm(res)
    if residual>=1.e-8:
        certificate=res/(res@f)
        dual=max(abs(A.T@certificate))
        if dual>1.e-7:raise ArithmeticError(('infeasibility',dual))
        return dict(ok=False,residual=residual,dual=dual,iterations=it,R=0.,support=0),None
    if max(abs(A@u-f))>1.e-9:raise ArithmeticError('primal error')
    active=abs(u)>1.e-10
    R=w@w
    return dict(ok=True,residual=residual,dual=0.,iterations=it,R=R,support=active.sum()),u
def map_matrix(panel,h,u):
    if u is None:raise ValueError('no unbiased solution')
    rows=panel['rows']
    a=[];b=[];weights=[]
    for z,(l,k,d,first,stop)in zip(u,rows):
        if abs(z)<=1.e-13:continue
        for i in range(first,stop):
            j=i+d
            a.append((i+l)*h+i);b.append((j+k)*h+j)
            weights.append(z/(stop-first))
    W=sparse.csr_matrix((weights,(a,b)),shape=(h*h,h*h))
    # Diagonal energy pairs and simultaneous conjugates have different variances.
    diag=np.arange(h)*(h+1)
    f=W[diag][:,diag]
    expected=float(W.data@W.data+f.data@f.data)
    if abs(expected-np.sum(u*u/panel['df']))>1.e-9:raise ArithmeticError('compression')
    return W
@lru_cache(None)
def operator(m,h=H,mode='arbitrary',memory=-1,order=1):
    panel=layout(m,h,mode,order)
    info,u=solve(panel,memory)
    return map_matrix(panel,h,u)
def features(x,center):
    n,h,_=x.shape
    v=x@x.transpose(0,2,1).conj()
    if np.ndim(center)>0:center=np.asarray(center).reshape(-1,1)
    diag=np.arange(h)
    v[:,diag,diag]-=center
    return v.reshape(n,h*h)
def apply(X,Y,W):
    return np.einsum('ni,ni->n',X,(W@Y.T).conj().T).real
def statistic(x,y,m,mode='arbitrary',center=(0.,0.),memory=-1,order=1):
    if x.shape[:2]!=y.shape[:2]or not all(np.iscomplexobj(v)and np.isfinite(v).all()for v in (x,y)):
        raise ValueError('complex records')
    W=operator(m,x.shape[1],mode,memory,order)
    return apply(features(x,center[0]),features(y,center[1]),W)
def obstruction(panel):
    # signed oriented overlap is the difference of sums of absolute
    # pseudocovariance lags and proper covariance lags, divided by 2.
    l,k,d,_,_=panel['rows'].T
    o=np.array([overlap(a,b,c)for a,b,c in zip(l,k,d)])
    p=np.sum(abs(np.array(panel['improper'])),axis=1)
    q=np.sum(abs(np.array(panel['noise'])),axis=1)
    err=o-.5*(panel['pseudo'].T@p-panel['proper'].T@q)
    if abs(err).max()>1.e-12:raise ArithmeticError('overlap')
    return o
def table():
    rows=[]
    for order,m in ((1,2),(1,3),(1,4),(2,3),(3,4)):
        h=max(2*m+2*order+2,H)
        for mode in ('point','arbitrary','window'):
            panel=layout(m,h,mode,order);o=obstruction(panel)
            R=network(m,h,mode,order)['resistance']
            prev=0.;possible=True
            for memory in range(-1,h):
                info,u=solve(panel,memory)
                if info['ok']:
                    if not possible or info['R']<prev-1.e-7:raise ArithmeticError('nesting')
                    prev=info['R']
                    if abs(o@u-1.)>1.e-8:raise ArithmeticError('slope')
                    if memory==-1 and abs(info['R']-R)>1.e-8:raise ArithmeticError(('reference',info,R))
                    if memory==h-1:raise ArithmeticError('impossibility')
                else:possible=False
                rows.append(dict(order=order,m=m,H=h,mode=mode,memory=memory,cells=len(o),
                      base=R,**info,relative=info['R']/R))
            recent=rows[-h-1:]
            print(order,m,h,mode,[(v['memory'],round(v['relative'],4))for v in recent if v['ok']],flush=True)
        layout.cache_clear()
    write('improper_bounds',rows)
if __name__=='__main__':table()
