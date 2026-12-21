"""Integer feasibility and obstruction certificates for unknown Gaussian image leakage."""
from rotorx_improper_degree import *
from collections import defaultdict

def threshold(m,n=1,mode='arbitrary',degree=1):
    return max(2,degree)*(m+n)-(3 if mode=='point'else 4)
def reverse(panel,m,n,mode,degree):
    # An exact integer proof. The polynomial made from the two Gaussian
    # contractions is also constant on each physical group.
    t=max(2,degree)*(m+n)-2
    def dual(pairs,pseudo):
        out=[]
        for a,b in pairs:
            # max(|a-b|,|a+b|) = |a|+|b|
            good=abs(a)+abs(b)==t
            if pseudo and mode!='point':good=good and a*b!=0
            out.append(int(good))
        return np.array(out)
    F=dual(panel['noise'],False);G=dual(panel['improper'],True)
    memory=threshold(m,n,mode,degree)+1
    if np.any(G[panel['length']>memory]):raise ArithmeticError('unsupported dual')
    c=panel['proper'].T@F-panel['pseudo'].T@G
    values=np.zeros(len(panel['groups']),int)
    signal=panel['signal']
    for j in range(len(values)):
        v=c[signal.indices[signal.indptr[j]:signal.indptr[j+1]]]
        if np.min(v)!=np.max(v):raise ArithmeticError(('nonphysical',j))
        values[j]=int(v[0])
    err=np.max(abs(c-signal.T@values))
    bias=values@panel['f']
    if err!=0. or bias!=degree*(-1)**(degree-1):raise ArithmeticError(('dual gap',err,bias))
    return dict(largest_lag=memory,integer_gap=int(bias),dual_error=err,dual_terms=int(sum(F)+sum(G)))
def quartet(m,n=1,mode='arbitrary'):
    ell=2*m;k=2*n
    h=1 if mode=='point'else 2
    for offset in (0,h):
        for sign in (1,-1):
            delay=-k if mode=='point'and sign==-1 else sign-k
            yield ell-offset,k-offset,delay,sign*(1 if offset==0 else -1)
def forward(panel,m,n,mode):
    loc={tuple(v[:3]):i for i,v in enumerate(panel['rows'])}
    z=np.zeros(len(loc))
    for l,k,d,w in quartet(m,n,mode):
        z[loc[l,k,d]]=w
    M=threshold(m,n,mode)
    A,f=linear(panel,M)
    err=np.max(abs(A@z-f))
    if err!=0.:raise ArithmeticError(('primal',m,n,mode,err))
    return dict(maximum=M,primal_error=err,primal_terms=int(np.count_nonzero(z)),
                centred_R=float(np.sum(z*z/panel['df'])))
def checks():
    rows=[];high=[]
    for m in range(2,7):
        for n in range(1,m):
            for mode in ('point','arbitrary','window'):
                h=2*(m+n)+1+int(mode!='point')
                p=power(m,h,n,mode,1)
                rows.append(dict(m=m,order=n,H=h,mode=mode,**forward(p,m,n,mode),**reverse(p,m,n,mode,1)))
                for degree in (2,3):
                    if m>4 or n!=1:continue
                    h2=max(h,degree*(m+n)+2)
                    u=power(m,h2,n,mode,degree)
                    high.append(dict(m=m,order=n,H=h2,mode=mode,degree=degree,**reverse(u,m,n,mode,degree)))
                layout.cache_clear()
    write('improper_certificates',rows);write('improper_higher',high)
    print('exact primal dual certificates',len(rows),len(high),flush=True)
if __name__=='__main__':checks()
