"""Minimum variance at an independent white Gaussian reference law.

This solver treats the physical lag and additive-noise cancellation
constraints as a bipartite incidence matrix. It does not use data when
computing the electrical flow. Subtract the REFERENCE total power, not
the energy of the record being scored, for the sharp variance statement.
"""
from rotorx_core import *
from collections import defaultdict
from functools import lru_cache
def origins(h,lag):
    return range(max(0,-lag),min(h,h-lag))
def partition(index):
    # Tokens are X, conjugate X, Y, conjugate Y.
    return tuple(sorted(tuple(int(j==i)for j in index)for i in set(index)))
def conjugate(p):
    return tuple(sorted((b,a,d,c)for a,b,c,d in p))
def overlap(l,k,d):
    length=max(0,min(max(0,l),max(d,d+k))-max(min(0,l),min(d,d+k)))
    return int(np.sign(l*k))*length
def physical_group(l,k,d,m,mode,order=1):
    o=overlap(l,k,d)
    tag=()
    if mode=='point':return k,o,tag
    index=(l,0,d,d+k)
    tag=partition(index)
    if l*order==m*k:tag=min(tag,conjugate(tag))
    if mode=='window':
        if {0,l}&{d,d+k}:return None
        if l==0 and min(d,d+k)<0<max(d,d+k):o=-1
        if k==0 and min(0,l)<d<max(0,l):o=-1
    elif mode!='arbitrary':raise KeyError(mode)
    return k,o,tag
def stencil(m,h=H,mode='arbitrary',order=1):
    if int(order)!=order or int(m)!=m or not 1<=order<m or h<2*m+2*order+1+int(mode!='point'):
        raise ValueError('need room for nonoverlap')
    delta=2*(m-order)
    rows=[];bins=[];lags=[]
    for k in range(-h+1,h-delta):
        l=k+delta
        for i in origins(h,l):
            for j in origins(h,k):
                d=j-i
                g=physical_group(l,k,d,m,mode,order)
                if g is None:continue
                rows.append((l,k,i,j))
                bins.append(g);lags.append(d)
    groups=sorted(set(bins))
    d0=sorted(set(lags))
    index0={g:i for i,g in enumerate(groups)}
    index1={d:len(groups)+i for i,d in enumerate(d0)}
    edges=np.array([[index0[g],index1[d]]for g,d in zip(bins,lags)])
    A=np.zeros((len(groups)+len(d0),len(rows)))
    A[edges[:,0],np.arange(len(rows))]=1.
    A[edges[:,1],np.arange(len(rows))]=-1.
    source=physical_group(2*m,2*order,1-2*order,m,mode,order)
    sink=physical_group(2*m,2*order,-1-2*order,m,mode,order)
    f=np.zeros(len(A));f[index0[source]]=1.;f[index0[sink]]=-1.
    return np.array(rows),A,f,edges,groups,d0
def potential(A,f,conductance=None):
    if conductance is None:conductance=np.ones(A.shape[1])
    R=A*conductance[None,:]
    L=R@A.T
    phi=np.linalg.lstsq(L,f,rcond=1.e-12)[0]
    current=R.T@phi
    if max(abs(A@current-f))>1.e-9:raise ArithmeticError('disconnected physical moments')
    return current,phi
@lru_cache(None)
def network(m,h=H,mode='arbitrary',order=1):
    cells,A,f,links,bins,d0=stencil(m,h,mode,order)
    w,p=potential(A,f)
    R=p@f
    if abs(w@w-R)>1.e-9 or R<=0.:raise ArithmeticError('resistance')
    return dict(cells=cells,A=A,f=f,w=w,p=p,edges=links,bins=bins,lags=d0,resistance=R)
def product(x,l):
    h=x.shape[1]
    start=max(0,-l);end=min(h,h-l)
    return np.einsum('nti,nti->nt',x[:,start+l:end+l],x[:,start:end].conj())
def moments(x,y,m,mode='arbitrary',center=(0.,0.),weights=None,order=1):
    n,h,p=x.shape
    if y.shape[:2]!=(n,h)or not all(np.iscomplexobj(z)and np.isfinite(z).all()for z in (x,y)):
        raise ValueError('complex sequences')
    z=network(m,h,mode,order);cells=z['cells']
    if weights is None:weights=z['w']
    if len(weights)!=len(cells):raise ValueError('lag mask')
    a,b=(np.asarray(v).reshape(-1,1)for v in center)
    out=np.zeros(n)
    for k in np.unique(cells[:,1]):
        idx=np.flatnonzero((cells[:,1]==k)&(abs(weights)>1.e-14))
        if not len(idx):continue
        l=k+2*(m-order)
        X=product(x,l);Y=product(y,k)
        if l==0:X-=a
        if k==0:Y-=b
        i,j=cells[idx,2:].T
        vals=X[:,i+min(l,0)]*Y[:,j+min(k,0)].conj()
        out+=vals.real@weights[idx]
    return out
def channels(x,y,m,mode):
    # Since l and k cannot both vanish, the raw statistic depends
    # affinely on the reference powers. These slopes have mean zero.
    n=len(x)
    raw=moments(x,y,m,mode)
    u=moments(x,y,m,mode,(1.,0.))-raw
    v=moments(x,y,m,mode,(0.,1.))-raw
    return np.column_stack([raw,u,v])
def variance(m,h,p,r,vx,vy,mode='arbitrary'):
    """vx,vy are PER CHANNEL complex variances at the white reference."""
    return .5*p*r*(vx*vy)**2*network(m,h,mode)['resistance']
def anisotropic(m,h,covx,covy,mode='arbitrary',order=1):
    """Independent orders at the white-in-time reference. Spatial correlation allowed."""
    def trace2(c):
        c=np.asarray(c)
        if c.ndim!=2 or c.shape[0]!=c.shape[1] or not np.allclose(c.conj().T,c)or np.linalg.eigvalsh(c).min()<=0.:
            raise ValueError('positive definite covariance required')
        return np.sum(abs(c)**2)
    return .5*trace2(covx)*trace2(covy)*network(m,h,mode,order)['resistance']
def table():
    rows=[];details=[]
    for m in (2,3,4):
        for h in (2*m+4,H,16,20,24):
            if any(v['m']==m and v['H']==h for v in rows):continue
            for mode in ('point','arbitrary','window'):
                z=network(m,h,mode);w=z['w'];p=z['p'];A=z['A'];f=z['f']
                active=abs(w)>1.e-12
                q=z['cells']
                row=dict(m=m,H=h,mode=mode,cells=len(w),active=active.sum(),nodes=len(p),
                       pairs=len(set(map(tuple,z['edges']))),r=z['resistance'],lower_unit=.5*w@w,
                       peak=abs(w).max(),bias=abs(A@w-f).max(),orthogonal=abs(w-A.T@p).max())
                rows.append(row)
                if h==H:
                    for k in np.unique(q[:,1]):
                        mask=q[:,1]==k
                        if not np.any(active&mask):continue
                        for d in np.unique(q[mask,3]-q[mask,2]):
                            sel=mask&(q[:,3]-q[:,2]==d)
                            flow=w[sel].sum()
                            if abs(flow)<1.e-11:continue
                            i=np.flatnonzero(sel)[0];l=q[i,0]
                            h0=physical_group(l,k,d,m,mode)
                            details.append(dict(m=m,mode=mode,l=l,k=k,delay=d,overlap=h0[1],
                                    positions=int(sel.sum()),individual=w[i],total=flow))
                    print(m,mode,'unit bound',row['lower_unit'],'active',row['active'],flush=True)
    write('resistance_bounds',rows);write('resistance_flow',details)
if __name__=='__main__':table()
