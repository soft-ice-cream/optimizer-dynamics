"""Apply the causal 288-hypothesis guard to a model or a frozen GRU estimate."""
from update import (nb,np,N,H,G,GRID,ALPHA,actions,bank,plans,track,run_nn,lru_cache)
OPTIONS=('bank288','point288','ledger288','gru','enhanced','point_gru','point_enhanced')

@nb.njit(cache=True,parallel=True)
def intervals(m,l,b,cut,alpha):
    out=np.zeros((len(m),2,H))
    for i in nb.prange(len(m)):
        keep=np.ones(2*G,np.bool_)
        x=l[i,0,:2*G]
        floor=np.max(x)
        cutoff=floor+np.log(alpha*np.mean(np.exp(x-floor)))
        for j in range(2*G):
            if x[j]<=cutoff:keep[j]=False
        for t in range(H):
            lo,hi=1.e100,-1.e100
            for j in range(2*G):
                if l[i,t+1,j]<=cut[i,t]:keep[j]=False
                if keep[j]:
                    u=2*(m[i,t,j]-b[i,t])
                    lo=min(lo,u)
                    hi=max(hi,u)
            if hi>=lo:
                out[i,0,t]=min(hi,0.)
                out[i,1,t]=max(lo,0.)
    return out

@lru_cache(maxsize=6)
def geometry(pos):
    return bank(pos),plans(pos,GRID,-pos)

def batch(a,pre,pos,neural=True):
    old,new=geometry(float(pos))
    m,l=track(a,pre,pos,pos,*old)
    alt,v=track(a,pre,pos,-pos,*new)
    def combine(x,y):
        u=np.concatenate((x[:,:G],y,x[:,G:]),axis=1)
        return np.ascontiguousarray(u.transpose(0,2,1))
    means,logs=combine(m,alt),combine(l,v)
    z,diag=actions(means,logs,ALPHA)
    b=z[:,0]
    if not neural:return z[:,4:7],b
    low,high=intervals(means,logs,b,diag[:,1],ALPHA).transpose(1,0,2)
    nn=np.stack([run_nn(a,pre,pos,m,l,net) for net in ('raw','evidence')],axis=1)
    def project(y):
        return b[:,None]+np.clip(y-b[:,None],low[:,None],high[:,None])
    if not np.allclose(project(z[:,4:5]),z[:,5:6],atol=1e-12,rtol=1e-12):
        raise AssertionError('point rule disagrees with direct projection')
    return np.concatenate([z[:,4:7],nn,project(nn)],axis=1),b

def reconstruct(a,history,pos,method='point288',scale=1.):
    """One nominal position per batch. Provide a fixed calibration scale if required."""
    a=np.asarray(a,dtype=float)
    history=np.ascontiguousarray(history,dtype=float)
    if a.ndim!=2 or len(a)==0 or history.shape!=(len(a),N) or not N<a.shape[1]<=N+H:
        raise ValueError('expected [B,96+t] and [B,96], 1<=t<=96')
    if not 0<=pos<=1 or not 0<=scale<=1 or method not in OPTIONS:
        raise ValueError('invalid position, method or scale')
    if not np.isfinite(a).all() or not np.isfinite(history).all():
        raise ValueError('missing input')
    t=a.shape[1]-N
    ix=OPTIONS.index(method)
    a=np.ascontiguousarray(np.pad(a,((0,0),(0,H-t))))
    pieces=[]
    for start in range(0,len(a),96):
        sl=slice(start,start+96)
        p,b=batch(a[sl],history[sl],float(pos),ix>=3)
        pieces.append(b[:,:t]+scale*(p[:,ix,:t]-b[:,:t]))
    return np.concatenate(pieces)
