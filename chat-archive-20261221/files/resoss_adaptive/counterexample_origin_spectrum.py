"""Small single-thread checks of the hidden-initial-state information formula.

DCT compression is compared to a dense Schur complement. The two mixture
diagnostics include rigorous population tail bounds prior to Monte Carlo.
The lower bound reveals every nuisance except the shared
clock indicator. The upper bound replaces the covariance by its prior mean
conditional on x and sigma. No score models, caches or training data are used.
"""
from common import np,save
from period_core import draws
from counterexample_joint import geometry
from scipy.special import expit

def check_dense():
    rows=[]
    for K in [2,3,12,37]:
        H=np.tri(K)
        P=np.tile(np.eye(4),(K,1))
        j=np.arange(1,K)
        t=np.pi*j/K
        h=np.sqrt(2/K)*np.cos(t[:,None]*(np.arange(K)+.5))
        a=1./(4*K*K*np.sin(t/2.)**2)
        b=-2.*np.sqrt(2.)*a*np.cos(t/2.)*(j%2)
        for m in [1,2,3]:
            for i,lam in enumerate([1.e-6,.01,2.]):
                seed=1880000000+10000*m+100*K+i
                d=draws(1,K,m,seed)
                R,_,_,C,S,_=geometry(d,m)
                R=R[0];C=C[0];S=S[0]
                Q=np.kron(np.eye(K),np.diag(S**2))+lam/K**2*np.kron(H@H.T,C)
                p=np.kron((np.arange(K)+.5)/K**1.5,R)
                M=np.linalg.solve(Q,P)
                a0=np.linalg.solve(P.T@M,M.T@p)
                root=np.linalg.solve(Q,p-P@a0)
                target=p@root
                V=np.diag(S**2)[None]+lam*a[:,None,None]*C[None]
                sol=np.linalg.solve(V,(b[:,None]*R)[:,:,None])[...,0]
                spec=np.sum(sol*b[:,None]*R)
                recovered=(h.T@sol).ravel()
                KQ=np.kron(h,np.eye(4))
                blocks=KQ@Q@KQ.T
                blockdiag=np.zeros_like(blocks)
                for j0,w in enumerate(V):
                    blockdiag[4*j0:4*j0+4,4*j0:4*j0+4]=w
                err=dict(cov=abs(blocks-blockdiag).max(),
                         weight=abs(recovered-root).max()/max(1.,abs(root).max()),
                         information=abs(spec/target-1.))
                assert max(err.values())<2.e-10,err
                rows.append(dict(K=K,m=m,c=lam,seed=seed,**err))
    save('counterexample_origin_spectrum',rows)
    print('DCT',len(rows),{k:max(r[k] for r in rows)for k in err},flush=True)

def phi(a,free):
    # Stable evaluation of (1-tanh(sqrt(u))/sqrt(u))/a near zero.
    div=4. if free else 1.
    u=a/div
    z=np.sqrt(u)
    direct=(1.-np.tanh(z)/z)/a
    local=(1./3.-u*(2./15.-u*(17./315.-u*(62./2835.-u*1382./155925.))))/div
    return np.where(u<1.e-3,local,direct)

def square(x):
    return np.sum(x*x,axis=1)

def params(m,n,seed):
    d=draws(n,1,m,seed)
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    r=abs(x)
    rel=(x[:,1]/r[:,1])*(x[:,0].conj()/r[:,0])**m
    sig=d[6]
    amp=2.**(-.5*(m+1))*np.column_stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m])/sig
    T=amp*rel.real[:,None]
    R=amp*rel.imag[:,None]*np.array([-1.,1.])
    D=d[2]*d[3]/sig**2
    Dmean=.5*(.18+.75)*.5*(.055+.22)/sig**2
    h=r*np.array([1,m])/sig
    v=d[5]*r/sig
    both=(d[8][:,:,0]==d[8][:,:,1]).all(axis=(1,2))
    a=D+v**2
    off=v[:,0]*v[:,1]
    m2=(.5**2+.5*1.75+1.75**2)/3.
    am=Dmean+m2*h**2
    om=.5*m2*h[:,0]*h[:,1]
    u=off*both
    V=np.empty((n,2,2))
    V[:,0,0]=a[:,0];V[:,1,1]=a[:,1];V[:,1,0]=V[:,0,1]=u
    eig,U=np.linalg.eigh(V)
    rotated=np.einsum('nij,ni->nj',U,T)
    rates=np.column_stack([D,eig])
    weights=np.column_stack([R,rotated])**2
    return D,Dmean,a,am,off,om,u,both,T,R,rates,weights

def mat(z,diag,off):
    return diag*z+off[:,None]*z[:,::-1]

def inverse(z,diag,off):
    det=diag[:,0]*diag[:,1]-off**2
    return (diag[:,::-1]*z-off[:,None]*z[:,::-1])/det[:,None]

def one(m,n,seed,c,J):
    D,Dm,a,am,off,om,u,both,T,R,rates,weights=params(m,n,seed)
    rng=np.random.default_rng(seed+200000)
    analytic_F=np.sum(weights*phi(c*rates,False),axis=1)
    analytic_D=np.sum(weights*phi(c*rates,True),axis=1)
    A=weights.sum(1)
    B=(rates*weights).sum(1)
    # Coefficients of the full loss and the binary-only conditional loss.
    full_coeff=17./20160.*(square((D-Dm)*R)+square(mat(T,a-am,u-om)))
    share_coeff=17./20160.*.25*square(off[:,None]*T[:,::-1])
    odds=np.zeros(n)
    dsq=np.zeros(n)
    high=np.zeros(n)
    rows=[]
    for j in range(1,J+1):
        alpha=1./(np.pi*j)**2
        delta=c*alpha
        v=1.+delta*a
        cross=delta*off
        # Simulate the actual binary nuisance from draws(), not its mean.
        h=cross*both
        s=np.sqrt(v[:,0])
        z=rng.standard_normal((n,2))
        y=z.copy()
        y[:,0]=s*z[:,0]
        y[:,1]=h/s*z[:,0]+np.sqrt(v[:,1]-(h/s)**2)*z[:,1]
        det=v[:,0]*v[:,1]-cross**2
        odds-=.5*(np.log1p(-cross**2/(v[:,0]*v[:,1]))+
                 (cross**2*np.sum(y*y/v,axis=1)-2.*cross*y[:,0]*y[:,1])/det)
        if j%2:
            coeff2=8.*alpha**2
            # Compute the difference of the two oracle scores divided by c
            # without subtracting two nearly equal floating-point scores.
            diff=alpha*off[:,None]*inverse(T,v,cross)[:,::-1]/v
            dsq+=coeff2*np.sum(diff*y,axis=1)**2
            # E ||r(C)-r(E[C|x,sig])||_Q^2 / c^2 has no linear MC error.
            zmean=inverse(T,1.+delta*am,delta*om)
            change=alpha*mat(zmean,a-am,u-om)
            dtan=(change*inverse(change,v,h)).sum(1)
            drad=np.sum((alpha*(D-Dm)*R/(1.+delta*Dm))**2/(1.+delta*D),axis=1)
            high+=coeff2*(dtan+drad)
        if j in [8,24,J]:
            # Integrate out the sign of every mode to remove cross terms.
            low=expit(odds)*expit(-odds)*dsq
            # The unseen modes also help infer the binary covariance. A
            # lower bound on squared Hellinger affinity controls that gain.
            attenuation=np.exp(-(c*off)**2/(6.*np.pi**4*j**3))
            norm2=square(D-Dm)+square(a-am)+2.*(u-om)**2
            tail=8.*norm2*A/(7.*np.pi**8*j**7)
            vals=dict(known=analytic_F,hidden=analytic_D,A=A,B=B,
                      gap_upper=high*c*c,gap_share=low*c*c,upper_coeff=full_coeff,
                      share_coeff=share_coeff,upper_scaled=high,share_scaled=low,
                      certified_high=(high+tail)*c*c,certified_low=low*attenuation*c*c)
            rows.append(dict(m=m,c=c,seed=seed,J=j,n=n,**{k:float(t.mean())for k,t in vals.items()}))
    return rows

def run():
    rows=[]
    for m in [1,2,3]:
        for c in [1.e-8,1.e-5,.001,.01,.1,1.]:
            block=[]
            for i in range(16):
                seed=1881000000+10000*m+i
                block.extend(one(m,1024,seed,c,64))
            rows.extend(block)
            def avg(k,j=64):return np.array([r[k]for r in block if r['J']==j]).mean()
            fd=avg('hidden')
            ff=avg('known')
            ratio=fd/ff
            if c==1.e-8:
                assert abs((ratio-.25)/(3.*c/40.*avg('B')/avg('A'))-1.)<.001
                assert abs(avg('upper_scaled')/avg('upper_coeff')-1.)<.002
            print(m,c,'I_D/F %.7g lower %.5g upper %.5g 24/64 %.5g share/c2 %.6g upper/c2 %.6g'%(
                 ratio,avg('gap_share')/fd,avg('gap_upper')/fd,avg('gap_share',24)/avg('gap_share'),
                 avg('share_scaled')/avg('share_coeff'),avg('upper_scaled')/avg('upper_coeff')),flush=True)
            save('counterexample_origin_mixture',rows)
if __name__=='__main__':
    check_dense()
    run()
