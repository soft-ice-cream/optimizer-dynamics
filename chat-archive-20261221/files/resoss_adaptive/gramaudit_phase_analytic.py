"""A strong deterministic comparator, based on the exact zero-clock kick map.

The known zero-heat trajectory is checked to be in the polynomial tube.
Mean and covariance include all terms through fourth thermal degree.
No physical draws enter either quantity. The weak-clock use is a baseline
only: the clock, marginalization and skewness terms are not expanded here.
"""
from common import np,save,time
from coframe_system import stack,physical,derivatives,S,Spec,unstack
from gramaudit_phase_erm import setup
from gramaudit_phase_micro import zero_variation
from itertools import combinations,product

def step(x,a,d):
    if abs(x[::2]).max()*np.sqrt(2.)>=4.:
        raise ArithmeticError('Fourth potential derivatives assume the unsaturated tube')
    g,b=d.factors
    angle=d.freq*2.*np.pi/S+d.h*np.array([0.,d.detune])
    R=np.zeros((4,4))
    R[::2,::2]=R[1::2,1::2]=np.diag(np.cos(angle))
    R[1::2,::2]=np.diag(np.sin(angle))
    R[::2,1::2]=-R[1::2,::2]
    y=x.copy()
    A=np.eye(4)
    H=np.zeros((4,4,4))
    T=np.zeros((4,4,4,4))
    C=np.zeros((4,4))
    f=derivatives(*(np.sqrt(2.)*x[::2]),d.m)
    for l in range(2):
        p=2*l+1
        scale=d.h*a[l]*g[l]
        y[p]=g[l]*x[p]+scale*f[l]/np.sqrt(2.)
        A[p,p]=g[l]
        A[p,0]=scale*f[2+l]
        A[p,2]=scale*f[3+l]
        H[p,0,0]=scale*f[5+l]/np.sqrt(2.)
        H[p,0,2]=H[p,2,0]=scale*f[6+l]/np.sqrt(2.)
        H[p,2,2]=scale*f[7+l]/np.sqrt(2.)
        if d.m==3:
            if l==0:T[p,0,0,2]=T[p,2,0,0]=T[p,0,2,0]=2.*scale
            else:T[p,0,0,0]=2.*scale
        C[p,p]=.5*b[l]**2
    return R@y,R@A,(R@H.reshape(4,-1)).reshape(H.shape),(R@T.reshape(4,-1)).reshape(T.shape),R@C@R.T

def rec(P,B,V,M,F,J,A,H,T,C):
    # u,v,w,z denote coefficients of noise powers 1 through 4.
    # M_ijk=E[(v_i-B_i)u_j u_k], J_ij=E[w_i u_j], F=E z.
    Y=M+B[:,None,None]*P
    H2=H.reshape(4,16)
    C0=A@M.reshape(4,16)@H2.T
    p0=A@P@A.T+C
    b0=A@B+H2@P.ravel()
    m0=np.einsum('ia,abc->ibc',A,A@M@A.T)+2.*((A@P)@H@(P@A.T))
    v0=A@V@A.T+C0+C0.T+2.*(P@H@P).reshape(4,16)@H2.T
    j0=A@J+2.*np.einsum('iab,bac->ic',H,Y)+3.*np.einsum('iabd,ab->id',T,P)@P
    f0=A@F+H2@(2.*J+V+np.outer(B,B)).ravel()+3.*np.einsum('iabc,cab->i',T,Y)
    return (.5*(p0+p0.T),b0,.5*(v0+v0.T),m0,f0,j0@A.T)

def no_clock(meta):
    d=meta['d']
    x=stack(meta['a']['z'])[0].copy()
    a=meta['a']['t'][0]
    P=np.zeros((4,4))
    B=np.zeros(4)
    V=np.zeros((4,4))
    M=np.zeros((4,4,4))
    F=np.zeros(4)
    J=np.zeros((4,4))
    peak=0.
    for _ in range(S*d.K):
        peak=max(peak,abs(x[::2]).max()*np.sqrt(2.))
        x,A,H,T,C=step(x,a,d)
        P,B,V,M,F,J=rec(P,B,V,M,F,J,A,H,T,C)
    W=meta['W']
    w=lambda x:W@x@W.T
    D=V+J+J.T
    if abs(x-meta['center']).max()>2.e-11:raise ArithmeticError('No-heat mismatch')
    mixed=np.einsum('ia,abc->ibc',W,W@M@W.T)
    return dict(two=W@B,four=W@F,cov2=w(P),cov4=w(D),var=w(V),cross=w(J),mixed=mixed,
                mean=W@(B+F),cov=w(P+D),peak=peak)

def sparse_grid(n):
    """Signed degree-5 reference on a Gaussian product."""
    count=1+2*n+2*n*(n-1)
    E=np.zeros((count,n))
    W=np.zeros(count)
    k=1
    for i in range(n):
        for sign in (-1.,1.):
            E[k,i]=sign*np.sqrt(3.)
            W[k]=(4.-n)/18.
            k+=1
    for i,j in combinations(range(n),2):
        for a,b in product((-1.,1.),repeat=2):
            E[k,i]=a*np.sqrt(3.)
            E[k,j]=b*np.sqrt(3.)
            W[k]=1./36.
            k+=1
    assert k==count
    W[0]=1.-W.sum()
    assert np.max(abs((E.T*W)@E-np.eye(n)))<1.e-10
    assert abs((E[:,0]**2*E[:,1]**2)@W-1.)<1.e-10
    return E,W

def sparse(meta):
    d=meta['d']
    if d.K!=1 or d.nu!=0.:raise ValueError('Use a small deterministic test')
    e,w=sparse_grid(2*S)
    n=len(w)
    t=meta['a']['t'].repeat(n,0)
    z=meta['a']['z'].repeat(n,0)
    e=e.reshape(n,1,2,S)
    c=np.zeros((n,1,S))
    h=.055
    grid=np.arange(-4.,5.)
    U=[]
    for a in grid:
        y=physical(z,t,e*(a*h),c,d,False)['end']
        x=(stack(y)-meta['center'])@meta['W'].T
        m=w@x
        P=((x-m).T*w)@(x-m)
        U.append(np.r_[m,P.ravel()])
    coeff=np.linalg.solve(np.vander(grid,increasing=True),np.array(U))/h**np.arange(len(grid))[:,None]
    return coeff

def check():
    rows=[]
    for K in (1,8,32,128):
        for scenario in (('none',)if K==1 else ('none','finite')):
            m=setup(K,scenario)
            tick=time.perf_counter()
            q=no_clock(m)
            sec=time.perf_counter()-tick
            b,p=zero_variation(m)
            err2=max(abs(q['two']-b).max(),abs(q['cov2']-p).max())
            err4=0.
            if K==1:
                h=sparse(m)
                err2=max(err2,abs(h[2]-np.r_[q['two'],q['cov2'].ravel()]).max())
                err4=abs(h[4]-np.r_[q['four'],q['cov4'].ravel()]).max()
            row=dict(K=K,scenario=scenario,seconds=sec,err2=err2,err4=err4,peak=q['peak'],
                     m2=np.linalg.norm(q['two']),m4=np.linalg.norm(q['four']),
                     c2=np.linalg.norm(q['cov2']-np.eye(4)),c4=np.linalg.norm(q['cov4']),
                     cross=np.linalg.norm(q['cross']),min_eig=np.linalg.eigvalsh(q['cov'])[0])
            print(row,flush=True)
            assert row['min_eig']>0. and err2<1.e-7 and err4<3.e-6
            rows.append(row)
    save('gramaudit_phase_analytic_check',rows)

if __name__=='__main__':check()
