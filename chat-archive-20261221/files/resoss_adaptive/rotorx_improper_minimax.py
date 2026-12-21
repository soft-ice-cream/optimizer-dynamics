"""Bias when an unknown cross pseudo-covariance spans one extra frame.

At the first excluded lag, one pair of absolute lags remains after
the zero conditions. The explicit quartet with time reversal attains
the minimum worst quadratic bias. Here we also minimize variance subject
to attaining that worst bias.
"""
from rotorx_improper_check import *

def obstruction_matrix(m,n,mode,legal=None):
    T=2*(m+n)-2
    d=int(mode!='point')
    if legal is None:legal=T-1-d
    maxlag=T-d
    a=np.arange(-maxlag,maxlag+1)
    u=abs(a[:,None]);v=abs(a[None,:])
    K=((u+v==T)&(np.minimum(u,v)>=d)&(np.maximum(u,v)>legal)).astype(float)
    return K
def sharp(mode):
    return .25 if mode!='point'else 1./np.sqrt(8.)
def axis(m,c,odd=False):
    v=np.zeros(2*m+1)
    if not c:
        if odd:raise ValueError('no odd vector at zero lag')
        v[m]=1.
    else:
        v[m+c]=1./np.sqrt(2.)
        v[m-c]=(-1. if odd else 1.)/np.sqrt(2.)
    return v
def multiply(p,M,v):
    # K(x) v is linear in compressed flow x.
    rows=[];cols=[];data=[]
    for j,(a,b)in enumerate(p['improper']):
        if max(abs(a),abs(b))>M:continue
        for s,t in ((a,b),(b,a)):
            if v[t+M]:
                rows.append(s+M);cols.append(j);data.append(.5*v[t+M])
    B=sparse.csr_matrix((data,(rows,cols)),shape=(len(v),len(p['improper'])))
    return B@p['pseudo']
def projection(A,b):
    x,info,it,err,*_=lsqr(A,b,atol=3.e-14,btol=3.e-14,iter_lim=8000,conlim=1.e13)
    if info not in (0,1,2)or err>1.e-8:raise ArithmeticError(('minimum norm',info,it,err))
    return x
def sign_identity(p,M):
    # In the arbitrary-frame model a second, independent identity fixes the
    # opposite-sign sum on the obstruction shell. Strict nesting can be
    # distinguished from sharing endpoints. Zero-length lags cancel out.
    l,k,d=p['rows'][:,:3].T
    U=abs(l-k);V=abs(l+k);D=abs(l-k-2*d);T=M+1
    F=((U==T)&(D<U)).astype(int)
    G=((V==T)&(D<V)).astype(int)
    for name,mapname,target in (('noise','proper',F),('improper','pseudo',G)):
        a,b=np.array(p[name]).T
        dual=((abs(a)+abs(b)==T)&(a*b<0)).astype(int)
        if np.any(p[mapname].T@dual!=target):raise ArithmeticError('opposite contraction')
    S=p['signal']
    x=S@(F-G)/(S@np.ones(len(F)))
    res=max(abs(x@p['f']),np.max(abs(S.T@x-(F-G))))
    if res!=0.:raise ArithmeticError('opposite-sign identity')
    return res
def least_variance(p,m,n,mode):
    M=threshold(m,n,mode)+1
    d=int(mode!='point')
    bound=sharp(mode)
    A,b=linear(p,M-1)
    scale=np.sqrt(p['df'])
    # Equality in the spectral bound forces both actions of K on each
    # extremal pair. These are affine constraints, including the odd pair.
    blocks=[A];rhs=[b]
    def add_pair(odd):
        v=axis(M,M,odd);w=axis(M,d,odd)
        blocks.extend([multiply(p,M,v),multiply(p,M,w)])
        rhs.extend([-bound*w,-bound*v])
    def solution():
        mat=sparse.vstack(blocks,format='csr').multiply(scale[None,:]).tocsr()
        target=np.concatenate(rhs)
        x=projection(mat,target)
        return x,np.max(abs(mat@x-target))
    add_pair(False)
    z,err=solution()
    x=z;integer=''
    if d:
        integer=sign_identity(p,M)
        add_pair(True)
        x,err=solution()
    if err>1.e-7:raise ArithmeticError(('linear',err))
    # The point model has a residual odd block. In the tested layouts it
    # meets the bound without extra constraints. Always check the spectrum.
    h=int(max(p['rows'][:,4]))
    worst=abs(adversary(kernel(p,x*scale,h),M)[0])
    if abs(worst-bound)>1.e-8:raise ArithmeticError(('residual spectrum',worst,bound))
    return x*scale,dict(even_R=z@z,minimum_R=x@x,sign_error=integer,linear=err)
def shell_solution(m,n,mode,legal,h):
    # Larger records allow a separate sharp construction even when the
    # legal memory is shorter than the maximum identifiable one.
    T=2*(m+n)-2;M=T-int(mode!='point')
    d=int(mode!='point')
    J=max(1+d,M-T//2+1)
    if h<T+2+J:raise ValueError('separation')
    f=obstruction_matrix(m,n,mode,legal)
    norm=np.linalg.svd(f,compute_uv=False).sum()
    locs=defaultdict(float)
    for num in range(d,T-d+1):
        if max(num,T-num)<=legal:continue
        factor=np.sqrt(2.)if num in (0,T)else 2.
        alpha=factor/norm
        shift=num+1
        for t in (0,shift):
            l=2*m-t;k=2*n-t
            for start in (0,J):
                q=1-2*n-start
                for delta in (q,l-k-q):
                    locs[l,k,delta]+=.5*alpha*(1 if (t==0)==(start==0)else -1)
    return locs,norm
def check_solutions():
    rows=[];wide=[]
    for n,m in ((1,2),(1,3),(1,4),(2,3),(3,4)):
        for mode in ('point','arbitrary'):
            h=max(H,2*(m+n)+2);M=threshold(m,n,mode)+1
            p,b=banks(m,mode,n,h)
            best,stats=least_variance(p,m,n,mode)
            b['minimax']=best
            lower=sharp(mode)
            J=obstruction_matrix(m,n,mode)
            nu=np.linalg.svd(J,compute_uv=False).sum()
            if abs(lower*nu-1.)>1.e-12:raise ArithmeticError('nuclear norm')
            for key in ('robust','explicit','minimax'):
                u=b[key]
                R=np.sum(u*u/p['df'])
                K=kernel(p,u,h)
                eig=abs(adversary(K,M)[0])
                old=abs(adversary(K,M-1)[0])
                block=K[h-1-M:h+M,h-1-M:h+M]
                dual=np.sum(J*block)
                row=dict(m=m,order=n,H=h,mode=mode,key=key,M=M,R=R,nuclear=nu,lower=lower,actual=eig,
                          previous=old,pairing=dual,**stats)
                if abs(dual+1.)>1.e-8 or old>1.e-8 or eig<lower-1.e-8:raise ArithmeticError(row)
                if key!='robust'and abs(eig-lower)>1.e-7:raise ArithmeticError(row)
                rows.append(row)
            r1,r2,r3=[x['R']for x in rows[-3:]]
            if r3<r1-1.e-8 or r3>r2+1.e-8:raise ArithmeticError('variance order')
            print(m,n,mode,'excess',rows[-3]['actual']/lower,'R',r1,r2,r3,'error',stats['linear'],flush=True)
            T=2*(m+n)-2
            h2=T+2+max(1+int(mode!='point'),M-T//2+1)
            p=layout(m,h2,mode,n)
            lookup={tuple(x[:3]):i for i,x in enumerate(p['rows'])}
            for L0 in range(-1,M):
                locs,nu=shell_solution(m,n,mode,L0,h2)
                u=np.zeros(len(lookup))
                for k,v in locs.items():u[lookup[k]]=v
                A,f=linear(p,L0)
                if max(abs(A@u-f))>1.e-9:raise ArithmeticError(('feasible',L0,max(abs(A@u-f))))
                K=kernel(p,u,h2)
                actual=abs(adversary(K,M)[0])
                if abs(actual*nu-1.)>1.e-9:raise ArithmeticError(('bias',L0,actual,nu))
                wide.append(dict(m=m,order=n,H=h2,mode=mode,legal=L0,stress=M,nuclear=nu,
                                 lower=1./nu,actual=actual,n_terms=len(locs),variance_R=np.sum(u*u/p['df'])))
            layout.cache_clear()
    write('improper_minimax',rows);write('improper_shell',wide)
if __name__=='__main__':check_solutions()
