"""Multiple resonant lag products with common small-diffusion sensitivity.

For a lag pair (r*m,r), compare overlap a with overlap b. Its population
mean divided by a-b is A*expm1(c)*exp(-r*L) times the arithmetic mean
of exp(t*c) over the integers b <= t < a.
This module contains only mapping operations on measured records.
"""
from rotorx_resistance import *
from rotorx_improper import apply,features,sparse
from itertools import product as cartesian

@lru_cache(None)
def construction(m,r,h=H,mode='frame',centered=False,memory=-1):
    d=(m-1)*r
    if mode not in ('point','frame','window'):raise ValueError(mode)
    rows=[];labels=[]
    for k in range(1-h,h-d):
        l=k+d
        for i in origins(h,l):
            for j in origins(h,k):
                if mode!='point'and {i,i+l}&{j,j+k}:continue
                if max(abs(i+l-j),abs(i-j-k))<=memory:continue
                o=overlap(l,k,j-i)
                if mode=='window'and ((l==0 and min(j,j+k)<i<max(j,j+k))
                                      or(k==0 and min(i,i+l)<j<max(i,i+l))):o=-1
                cols=[('noise',j-i),('physical',k,o)]
                if centered:cols+=[('row',k,i),('col',k,j)]
                rows.append((l,k,i,j));labels.append(cols)
    tags=sorted(set(v for u in labels for v in u))
    possible=sorted(t[-1]for t in tags if t[:2]==('physical',r))
    if len(possible)<2:return None
    lookup={v:i for i,v in enumerate(tags)}
    A=np.zeros((len(tags),len(rows)))
    for i,u in enumerate(labels):
        for tag in u:A[lookup[tag],i]=1.
    goals=[];meta=[]
    b=possible[0]
    for a in possible[1:]:
        z=np.zeros(len(tags))
        z[lookup['physical',r,a]]=1./(a-b)
        z[lookup['physical',r,b]]=-1./(a-b)
        goals.append(z);meta.append((r,a,b))
    goals=np.column_stack(goals)
    if centered:
        u,s,t=np.linalg.svd(A,full_matrices=True);rank=(s>1.e-9).sum()
        W=t[:rank].T@((u[:,:rank].T@goals)/s[:rank,None])
        Z=t[rank:].T.copy()
    else:
        W=A.T@np.linalg.lstsq(A@A.T,goals,rcond=1.e-12)[0]
        Z=None
    keep=np.max(abs(A@W-goals),axis=0)<1.e-9
    if not np.any(keep):return None
    return dict(cells=np.array(rows),A=A,goals=goals[:,keep],meta=np.array(meta)[keep],w=W[:,keep],Z=Z)
def tangent(cells,m,h,ratio=1.,drift=1.6,rho=0.):
    l,k,i,j=cells.T
    I=np.eye(h);K=np.minimum.outer(np.arange(h),np.arange(h))
    rx=I[i+l]+I[i];px=I[i+l]-I[i]
    ry=I[j+k]+I[j];py=I[j+k]-I[j]
    s=l-m*k
    x=rx@rx.T;y=ry@ry.T
    p=px@px.T+ratio*(px@K@px.T)
    q=py@py.T+ratio*m*m*(py@K@py.T)
    u=rho*m*ratio*(px@K@py.T)
    a=np.sinc(np.add.outer(s,s)*(drift/np.pi))
    b=np.sinc(np.subtract.outer(s,s)*(drift/np.pi))
    return .5*((a+b)*(x*y+p*q+u*u.T)+(b-a)*(x*q+p*y))
def tangent_weights(design,m,h,ratio=1.,drift=1.6,rho=0.,penalty=.0005):
    V=tangent(design['cells'],m,h,ratio,drift,rho)
    w=design['w'];Z=design['Z']
    if Z is None:raise ValueError('must cancel linear response')
    if Z.shape[1]:
        Q=Z.T@V@Z
        scale=penalty*np.trace(Q)/len(Q)
        w=w-Z@np.linalg.solve(Q+scale*np.eye(len(Q)),Z.T@V@w)
    if max(abs(design['A']@w-design['goals']).ravel())>1.e-8:raise ArithmeticError('calibration')
    return w,np.diag(w.T@V@w)
def mapping(cells,w,h):
    l,k,i,j=cells.T
    active=abs(w)>1.e-11
    return sparse.csr_matrix((w[active],(((i+l)*h+i)[active],((j+k)*h+j)[active])),shape=(h*h,h*h))
@lru_cache(None)
def kernels(m,h=H,mode='frame',memory=-1):
    out={}
    for r in range(1,(h-1)//m+1):
        for centered in (False,True):
            panel=construction(m,r,h,mode,centered,memory)
            if panel is None:continue
            options={'noise':panel['w']} if not centered else {
                'balanced':tangent_weights(panel,m,h)[0],
                'white':tangent_weights(panel,m,h,0.)[0],
                'fast':tangent_weights(panel,m,h,10.)[0],
                'stable':tangent_weights(panel,m,h,1.,penalty=.1)[0]}
            for label,w in options.items():
                for meta,col in zip(panel['meta'],w.T):
                    key=tuple(meta)+(label,)
                    out[key]=mapping(panel['cells'],col,h)
    return out
def measure(x,y,m,mode='frame',memory=-1,prefer=('noise','balanced','white','fast','stable')):
    n,h,p=x.shape
    X=features(x,0.);Y=features(y,0.)
    diag=np.eye(h).reshape(h*h)
    out={}
    for (r,a,b,k),W in kernels(m,h,mode,memory).items():
        if k not in prefer:continue
        atom=apply(X,Y,W)
        out[r,a,b,k]=atom
        if k=='noise':
            out[r,a,b,'xc']=-Y.real@(W.T@diag)
            out[r,a,b,'yc']=-X.real@(W@diag)
    return out
def table():
    out=[]
    for mode in ('point','frame','window'):
        for m in (2,3,4):
            begin=time.perf_counter()
            for r in range(1,(H-1)//m+1):
                for centered in (False,True):
                    p=construction(m,r,H,mode,centered)
                    if p is None:continue
                    V=tangent(p['cells'],m,H)
                    w=p['w']
                    k,v=(tangent_weights(p,m,H) if centered else(w,np.diag(w.T@V@w)))
                    err=abs(p['A']@k-p['goals']).max()
                    for i,(_,a,b)in enumerate(p['meta']):
                        out.append(dict(m=m,mode=mode,r=r,upper=a,lower=b,centered=centered,
                                  cells=len(k),rank=np.linalg.matrix_rank(p['A'],tol=1.e-9),
                                  reference=.5*(w[:,i]@w[:,i]),tangent=(v[i]if centered else''),
                                  null_at_design=.5*(k[:,i]@k[:,i]),constraint=err))
            print(mode,m,round(time.perf_counter()-begin,1),[(v['r'],int(v['upper']),int(v['lower']),
                   round(float(v['tangent']),2))for v in out if v['mode']==mode and v['m']==m and v['centered']],flush=True)
            construction.cache_clear()
    write('weak_dictionary',out)
if __name__=='__main__':table()
