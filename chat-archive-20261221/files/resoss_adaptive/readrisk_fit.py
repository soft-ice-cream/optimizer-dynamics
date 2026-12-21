"""Fit the readouts. Compute risk differences without the irreducible variance."""
from readrisk_data import *
from scipy.special import roots_legendre
from math import comb
MAIN=('t','rb','weak','fixed','path','pair')
ALL=('teacher',*MAIN,'pair2','asym','zero')
def population(m,n):
    """Integrate the static design law after taking the short-window limit."""
    xx,ww=roots_legendre(n)
    a=1.15+.7*xx
    d=(.089+.071*xx)**2
    r,s,u,v=np.meshgrid(a,a,d,d,indexing='ij')
    w=np.einsum('i,j,k,l->ijkl',ww,ww,ww,ww).ravel()/16.
    r,s,u,v=(x.ravel()for x in (r,s,u,v))
    f=context(np.sqrt(np.stack([r,s],1)),np.stack([u,v],1))
    I=(m*m*r**(m-1)*s/u+r**m/v)/(12.*2.**(m+1))
    E=lambda k:(r*.5)**k*comb(2*k,k)
    H=(m*m*E(m-1)*s+E(m))*.25*np.log(.22/.055)/(.22-.055)*np.log(.75/.18)/(.75-.18)
    law=lambda h:f.T@(f*(I*w*h)[:,None])
    A=law(1.);B=law(I);D=law(H)
    assert np.linalg.eigvalsh(A)[0]>1.e-3 and abs(w.sum()-1.)<1.e-10
    out={}
    for p in P:
        J=np.trace(np.linalg.solve(A[:p,:p],B[:p,:p]))
        L=np.trace(np.linalg.solve(A[:p,:p],D[:p,:p]))
        k=AMP**2*J
        out[p]=dict(I=A[0,0],J=J,L=L,eigen=np.linalg.eigvalsh(A[:p,:p])[0],
                t=p/3.,rb=AMP**2*L/9.,path=k*11./45.,pair=k*28./45.,
                pair2=k*14./45.,weak=k/15.,fixed=k*.4)
    return out
def verify_limit():
    rows=[]
    for m in (1,3):
        alt=population(m,16)
        x=population(m,24)
        y=population(m,30)
        for p in P:
            a=max(abs(alt[p][k]/y[p][k]-1.) for k in x[p])
            e=max(abs(x[p][k]/y[p][k]-1.)for k in x[p])
            print(m,p,a,e,flush=True)
            assert e<1.e-9
            rows.append(dict(m=m,p=p,rel16=a,rel24=e,**y[p]))
    save('readrisk_limits',rows)
def evaluate(v,p,n):
    i=int(v['i']);u=int(v['u'])
    K,m,la=DESIGN[i]
    assert int(v['seed'])==seed(i,u)
    b=la/np.sqrt(K)
    group=dict(i=i,K=K,m=m,la=la,b=b,u=u,p=p,n=n)
    # Coefficients and moments are in units of b. Scale back on reporting.
    X=v['x'][:n,:p];xm=v['pair'][:n,:p]
    yt=v['t'][:n]
    Z=v['x'][N:,:p];zm=v['pair'][N:,:p]
    assert len(Z)==TEST
    S=(Z.T@Z+zm.T@zm)/float(2*TEST)
    s=(Z-zm).T@v['t'][N:]/(2.*TEST*b)
    wref=np.zeros(p);wref[0]=AMP/3.
    s2=Z.T@v['teacher'][N:]/(TEST*b)
    S2=Z.T@Z/TEST
    cols={};info={}
    for k in ALL:
        if k in ('asym','zero'):
            cols[k]=wref.copy()if k=='asym'else np.zeros(p)
            info[k]=dict(reject=0,bound=0.,low=0.,eigen=0.)
            continue
        A=X.T@X/n
        labels=k in ('teacher','weak','fixed','t','rb')
        if labels:
            d=v[k][:n]/b
            B=X.T@d/n
        elif k=='path':
            B=v['path'][:n,:p].T@(.5*(1.-yt*yt))*AMP/(n*b)
        elif k in ('pair','pair2'):
            h=n//2 if k=='pair'else n
            A=(X[:h].T@X[:h]+xm[:h].T@xm[:h])/(2.*h)
            B=(X[:h]-xm[:h]).T@yt[:h]/(2.*h*b)
        else:raise KeyError(k)
        eigen=np.linalg.eigvalsh(A)[0]
        reject=eigen<1.e-6
        inv=np.linalg.inv(A)if not reject else np.zeros_like(A)
        cols[k]=inv@B if not reject else wref.copy()
        upper=delta=0.
        if labels:
            lev=((X@inv@S@inv)*X).sum(1)
            phi=v['g'][:n]/b
            V=(v['teacher'][:n]/b-phi)**2
            D=(d-phi)**2
            upper=np.mean(lev*D)
            delta=np.mean(lev*(D-V))
        info[k]=dict(reject=int(reject),bound=upper,low=delta,eigen=eigen)
    rows=[]
    for k,w in cols.items():
        g=cols['teacher']
        loss=lambda x:(w-x)@(S@(w+x)-2.*s)
        diff=loss(g)
        sub=(w-g)@(S2@(w+g)-2.*s2)
        scale=b*b if k=='t'else la if k=='rb'else 1.
        row=dict(**group,key=k,delta=diff,raw=diff*b*b,gain=-loss(np.zeros(p)),versus_asym=loss(wref),
          alt=sub,leading=n*scale*diff,secondary=n*scale*sub,
          energy=(w-wref)@S@(w-wref),**info[k])
        row['leading_bound']=scale*row['bound']
        row['leading_low']=scale*row['low']
        row.update({f'coef_{j}':w[j]if j<len(w)else 0. for j in range(max(P))})
        if not np.isfinite([v for z,v in row.items()if z!='key']).all():raise ArithmeticError
        rows.append(row)
    return rows,S
def run():
    verify_limit()
    rows=[];cov=[]
    for i,(K,m,la)in enumerate(DESIGN):
        sig=[]
        for u in range(REPS):
            v=load(path(i,u))
            for p in P:
                for n in LEVELS:
                    vals,S=evaluate(v,p,n)
                    rows.extend(vals)
            sig.append(S)
        # The covariance of estimated coefficients is paired with the independent
        # held-out Gram matrix. Inference does not use any fitting observations.
        for p in P:
            M=np.mean(sig,axis=0)[:p,:p]
            for n in LEVELS:
                for k in ALL:
                    x=[r for r in rows if r['p']==p and r['n']==n and r['i']==i and r['key']==k]
                    y=np.array([[r[f'coef_{j}']for j in range(p)]for r in x])
                    assert len(y)==REPS
                    scale=la**2/K if k=='t'else la if k=='rb'else 1.
                    dz=y-y.mean(0)
                    d=((dz@M)*dz).sum()/(len(y)-1.)
                    cov.append(dict(i=i,K=K,m=m,la=la,p=p,n=n,key=k,variance=d,leading=scale*n*d))
        save('readrisk_runs',rows)
        save('readrisk_cov',cov)
        print(i,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='limit':verify_limit()
    else:raise ValueError
