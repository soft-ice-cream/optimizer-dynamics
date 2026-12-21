"""Independent bounded-potential derivatives, dense projection and clock checks."""
from common import np,save
from scipy.linalg import block_diag
import mpmath as mp
import period_core as pc
import period_flow_fast_bounded as fast
import period_bounded as bd
import period_flow_kernel_check as dense

def local_checks():
    mp.mp.dps=60
    def cap(x):
        t=abs(x)-4
        return x if t<=0 else mp.sign(x)*(4+t/(1+t**4)**mp.mpf('.25'))
    orders=((1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))
    rows=[]
    grid=(-12.,-5.3,-4.7,-4.00001,-4.,-3.99999,-.4,0.,1.2,3.99999,4.,4.00001,4.2,4.9,7.)
    for m in (1,2,3):
        for j,x in enumerate(grid):
            y=grid[(2*j+1)%len(grid)]
            value=lambda a,b:cap(a)**m*cap(b)
            expected=np.array([float(mp.diff(value,(mp.mpf(x),mp.mpf(y)),order))for order in orders])
            got=np.asarray(bd.derivatives(x,y,m))
            row=dict(m=m,x=x,y=y,absolute=abs(expected-got).max(),
                     relative=np.max(abs(expected-got)/(1.+abs(expected))))
            if row['relative']>1.e-9:raise ArithmeticError(row)
            rows.append(row)
    save('period_global_flow_bounded_local',rows)
    print('potential max absolute',max(r['absolute']for r in rows),flush=True)

def saturation(v):
    sign=np.where(v.real>=0.,1.,-1.)
    t=sign*v-4.
    active=t.real>0.
    t=np.where(active,t,0.)
    return np.where(active,sign*(4.+t/(1.+t**4)**.25),v),(1.+t**4)**(-1.25)

def grad(x,y,m):
    s,u=saturation(x);r,w=saturation(y)
    return m*s**(m-1)*u*r,s**m*w

def impulse(d,m,tau,c):
    vals=[dense.matrix(d,m,tau,l,c) for l in (0,1)]
    A=block_diag(*(v[0] for v in vals))
    Q=block_diag(*(np.column_stack((v[2],np.zeros((len(v[2]),2*c.shape[0])))) for v in vals))
    o=np.concatenate([v[1] for v in vals]);x=np.concatenate([v[3] for v in vals])
    return A,Q,o,x

def independent(d,m,tau,t,y,v):
    K=len(y);N=K*pc.S;P=N+2*K
    q,p,F,gamma,det,nu,sig,xi,c,eta=d
    h=tau/N
    g=np.exp(-2*gamma*h);b=np.sqrt(-F*np.expm1(-4*gamma*h))
    w=-h*g/b
    # Independent complex displacement-momentum replay under a saturated potential.
    z=q+1j*p
    x=np.empty((2,N));u=np.empty((2,N))
    for j in range(N):
        k,l=divmod(j,pc.S)
        x[:,j]=z.real
        ff=np.array(grad(z[0].real,z[1].real,m))
        u[:,j]=xi[k,:,l]+t*w*ff*(.5 if j==0 else 1.)
        alpha=2*np.pi*np.array([1,m])/pc.S+h*det+np.sqrt(h)*nu*c[k,:,l]
        z=(z.real+1j*(g*z.imag+b*u[:,j]))*np.exp(-1j*alpha)
    step=np.ones(N);step[0]=.5
    def force(z):
        a,b=grad(z[:N],z[N:],m)
        return np.r_[w[0]*a*step,np.zeros(2*K),w[1]*b*step,np.zeros(2*K)]
    U=np.concatenate([np.r_[u[l],eta[:,l].ravel()] for l in (0,1)])
    e=np.concatenate([np.r_[xi[:,l].ravel(),eta[:,l].ravel()] for l in (0,1)])
    obs=np.stack([y.T.real,y.T.imag],axis=-1).ravel()
    A,Q,o,X=impulse(d,m,tau,c)
    G=A@A.T
    L=np.linalg.solve(G,A).T
    mu=L@(obs-o)
    x=x.ravel()
    err=max(abs(A@U+o-obs).max(),abs(X+Q@U-x).max())
    D=force(x)
    W=D-L@(A@D)
    eps=1.e-22
    jw=force(x+1j*eps*(Q@W)).imag/eps
    tr=0.;tr_second=0.
    for l in (0,1):
        qrows=Q[l*N:l*N+N]
        cross=qrows[:,l*P:l*P+N]
        cv=np.diag(cross)-np.einsum('ij,ji->i',qrows@L,A[:,l*P:l*P+N])
        test=x.astype(complex);test[l*N:l*N+N]+=1j*eps
        derivative=force(test).imag[l*P:l*P+N]/eps
        tr+=derivative@cv
        if l:tr_second=derivative@cv
    raw=e@D;force_score=e@(D-W+t*jw)+tr
    # Complex-step derivative of the whole empty log-likelihood plus
    # finite-coupling density tilt on mu(a)+Pi(a)(U-mu) at fixed Y.
    Ap,Qp,op,Xp=impulse(d,m,tau,c+1j*eps*v)
    Gp=Ap@Ap.T
    rest=U-mu
    Ut=rest+Ap.T@np.linalg.solve(Gp,obs-op-Ap@rest)
    Dt=force(Xp+Qp@Ut)
    logp=-.5*(np.log(np.linalg.det(np.linalg.solve(G,Gp)))+(obs-op)@np.linalg.solve(Gp,obs-op))
    tilt=t*(Dt@Ut-.5*t*(Dt@Dt))
    prior=(c[:,0]*v[:,0]).sum()
    if not np.array_equal(c[:,0],c[:,1]):prior+=(c[:,1]*v[:,1]).sum()
    return raw,force_score,prior-(logp+tilt).imag/eps,err,tr_second

def check():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(3,.51,'independent'),(12,.72,'mix'))):
            seed=1457000000+m*10000+j*100
            n=6;d=pc.draws(n,K,m,seed,tau,clock)
            d[0][:]=np.array([[4.,-3.5],[-4.,4.5],[4.0001,-5.1],[-4.0001,4.0001],
                              [5.35,4.46],[.2,-.3]])
            d[6][0]=.018;d[6][1]=.16
            t=np.array([.8,-.8,.4,0.,-.7,.25])
            y,raw,heat,coeff,peak=fast.parts(d,m,t,tau)
            common=(d[8][:,:,0]==d[8][:,:,1]).all((1,2))
            v=np.random.default_rng(seed+37).normal(size=y.shape)
            v[common,:,1]=v[common,:,0]
            v*=np.sqrt(tau/(K*pc.S))
            clockscore=np.einsum('nkl,nkl->n',coeff,v)
            v=np.broadcast_to(v[...,None],d[8].shape)
            for i in range(n):
                ref=np.array(independent(tuple(a[i] for a in d),m,tau,t[i],y[i],v[i]))
                got=np.array([raw[i],heat[i],clockscore[i]])
                dif=abs(got-ref[:3])
                row=dict(m=m,K=K,tau=tau,clock=clock,shared=bool(common[i]),seed=seed,idx=i,
                         theta=t[i],peak=peak[i],path=dif[0],force=dif[1],clock_error=dif[2],
                         scaled=np.max(dif/(1.+abs(ref[:3]))),wave_error=ref[3],second_trace=ref[4])
                if max(row['scaled'],row['wave_error'])>1.e-6:raise ArithmeticError((row,got,ref))
                rows.append(row)
            print('checked',m,K,flush=True)
    save('period_global_flow_bounded_check',rows)
    print({k:max(abs(r[k])for r in rows)for k in ('path','force','clock_error','scaled','wave_error','second_trace')})
if __name__=='__main__':local_checks();check()
