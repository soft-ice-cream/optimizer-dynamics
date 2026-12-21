"""Conditionally Gaussian checks of fixed-slow-horizon likelihood transfer.

Standalone deterministic linear algebra given the Brownian clock samples.
This does not estimate the information of the marginal mixture over clocks.
"""
import os
if __name__=="__main__":
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

S,P,n=32,16,2
d=2*n
omega=2*np.pi/S
gamma=np.array([.16,.092])
force=np.array([.52,.41])
speed=np.array([1.23,.83])
detune=np.array([.65,-.25])
sense=np.array([.072,.086])
x_init=np.array([.86,-.42,-.58,.94])  # (q,-p)/sqrt(2)
adj=np.array([[0.,1.],[1.,0.]])
theta0=.55
tau=1.
C=np.column_stack([np.cos(2*omega*np.arange(P)),np.sin(2*omega*np.arange(P))])
DEMOD=np.kron(np.sqrt(2)/P*C.T,np.eye(n))


def _rotation(angle):
    a=np.cos(angle)[...,None]*np.eye(n)
    b=np.sin(angle)[...,None]*np.eye(n)
    return np.concatenate([np.concatenate([a,-b],-1),np.concatenate([b,a],-1)],-2)


def _actual(dw,theta):
    K=len(dw)
    h=tau/K/S
    a=np.exp(-2*gamma*h)
    b=np.sqrt(force*(-np.expm1(-4*gamma*h)))
    m=d+S*n
    X=np.broadcast_to(np.eye(d,m,dtype=np.result_type(theta,float)),(K,d,m)).copy()
    q,p=X[:,:n],X[:,n:]
    obs=[]
    for j in range(S):
        if j%2==0:obs.append(np.sqrt(2.)*q)
        theta_h=theta*h
        if j==0:
            theta_h=np.full((K,1,1),theta_h)
            theta_h[0]*=.5
        p=a[None,:,None]*(p+theta_h*(adj@q))
        p[:,:,d+j*n:d+(j+1)*n]-=np.diag(b/np.sqrt(2))
        ang=omega+h*detune+speed*dw[:,j]
        c=np.cos(ang)[...,None]
        s=np.sin(ang)[...,None]
        q,p=c*q-s*p,s*q+c*p
    total=np.concatenate([q,p],axis=1)
    obs=np.concatenate(obs,axis=1)
    return total[:,:,:d],total[:,:,d:],obs[:,:,:d],obs[:,:,d:]


def _average(dw,theta,frozen=False):
    K=len(dw)
    eps=tau/K
    D=-np.diag(gamma)
    B=np.diag(detune)+.5*theta*adj
    drift=np.block([[D,-B],[B,D]])
    R=_rotation(dw.sum(1)*speed)
    T=R@(np.eye(d)+eps*drift)
    L=R@np.diag(np.tile(np.sqrt(eps*gamma*force),2))
    delta=np.zeros_like(dw)
    if not frozen:delta[:,1:]=dw.cumsum(axis=1)[:,:-1]
    angles=(omega*2*np.arange(P))[None,:,None]+speed*delta[:,::2]
    H=np.sqrt(2.)*_rotation(angles)[:,:,:n].reshape(K,P*n,d)
    return T,L,H,np.zeros_like(H)


def _law(dw,theta,mode="actual",view="frame"):
    K=len(dw)
    if mode=="actual":T,L,H,E=_actual(dw,theta)
    else:T,L,H,E=_average(dw,theta,mode=="frozen")
    if view=="frame":
        H=DEMOD@H
        E=DEMOD@E
        var=np.tile(sense**2,2)
    elif view=="raw":var=np.tile(P*sense**2,P)
    else:raise ValueError(view)
    r=len(var)
    G=np.zeros((K*r,K*d),dtype=T.dtype)
    history=np.zeros((d,K*d),dtype=T.dtype)
    mu=np.empty((K,r),dtype=T.dtype)
    x=x_init.copy()
    for j in range(K):
        mu[j]=H[j]@x
        G[j*r:(j+1)*r]=H[j]@history
        x=T[j]@x
        history=T[j]@history
        history[:,j*d:(j+1)*d]=np.eye(d)
    Q=L@L.swapaxes(1,2)
    B=L@E.swapaxes(1,2)
    A=E@E.swapaxes(1,2)
    def prod(mat):
        return np.einsum('ijk,jkl->ijl',G.reshape(-1,K,d),mat).reshape(K*r,-1)
    cross=prod(B)
    cov=prod(Q)@G.T+cross+cross.T
    for j in range(K):
        sel=slice(j*r,(j+1)*r)
        cov[sel,sel]+=A[j]+np.diag(var)
    return mu.ravel(),cov,G


def _whiten(L,Z):
    return solve_triangular(L,Z,lower=True,check_finite=False)


def _both(L,V):
    return _whiten(L,_whiten(L,V).T).T


def _params(dw,mode="actual",view="frame"):
    step=1.e-20
    m,V,G=_law(dw,theta0+step*1j,mode,view)
    L=np.linalg.cholesky(V.real)
    t=_whiten(L,m.imag/step)
    B=_both(L,V.imag/step)
    return dict(m=m.real,V=V.real,dm=m.imag/step,dV=V.imag/step,G=G.real,L=L,t=t,B=B,
                info=float(t@t+.5*np.sum(B*B)))

def _compare(a,b,K):
    eps=tau/K
    nobs=len(b["m"])
    L=b["L"]
    z=_whiten(L,a["m"]-b["m"])
    Q=_whiten(L,a["L"])
    kl=.5*(z@z+np.sum(Q**2)-nobs)-np.log(np.diag(Q)).sum()
    R=_both(L,a["V"]-b["V"])
    diffT=_whiten(L,a["dm"]-b["dm"])
    diffB=_both(L,a["dV"]-b["dV"])
    # Evaluate the surrogate score on the true conditional Gaussian law exactly.
    B=b["B"]
    M=Q.T@B@Q
    const=z@b["t"]+.5*(z@B@z+np.trace(M)-np.trace(B))
    linear=Q.T@(b["t"]+B@z)
    mse=const**2+np.sum((linear-a["t"])**2)+.5*np.sum((M-a["B"])**2)
    A=_whiten(L,b["G"]*np.sqrt(eps))
    norm=np.linalg.norm
    ans=dict(white_mean=norm(z),white_cov_fro=norm(R),white_d_mean=norm(diffT),
             white_d_cov_fro=norm(diffB),kl_actual_to_proxy=kl,
             score_rmse=np.sqrt(mse),I_actual=a["info"],I_proxy=b["info"],
             max_col_norm=norm(A,axis=0).max(),white_G_fro=norm(A))
    return {key:float(x) for key,x in ans.items()}


def _checks():
    rng=np.random.default_rng(1370000000)
    K=5
    dw=rng.standard_normal((K,S,n))*np.sqrt(tau/(S*K))
    out={}
    for mode in ("actual","average","frozen"):
        a=_params(dw,mode)
        h=1.e-4
        plus,minus=(_law(dw,theta0+x,mode) for x in [h,-h])
        err=[float(np.max(abs((plus[i]-minus[i])/(2*h)-a[key])))
             for i,key in enumerate(("dm","dV"))]
        def logdensity(y,u,V):
            L=np.linalg.cholesky(V)
            z=_whiten(L,y-u)
            return -.5*(z@z)-np.log(np.diag(L)).sum()
        z=rng.standard_normal(len(a["m"]))
        y=a["m"]+a["L"]@z
        score_fd=(logdensity(y,*plus[:2])-logdensity(y,*minus[:2]))/(2*h)
        score=z@a["t"]+.5*(z@a["B"]@z-np.trace(a["B"]))
        out[mode]=dict(dm=err[0],dV=err[1],score=float(abs(score-score_fd)))
        assert max(out[mode].values())<5.e-6
    # The reference explicitly applies two half kicks. The main code has
    # a single half kick at the start, then merges subsequent pairs.
    h=tau/K/S
    a=np.exp(-2*gamma*h)
    b=np.sqrt(force*(-np.expm1(-4*gamma*h)))
    eta=rng.standard_normal((K,S,n))
    q=np.sqrt(2)*x_init[:n]
    p=-np.sqrt(2)*x_init[n:]
    obs=[]
    for j in range(K):
        for l in range(S):
            if l%2==0:obs.append(q.copy())
            p=p-.5*h*theta0*(adj@q)
            p=a*p+b*eta[j,l]
            phi=omega+detune*h+speed*dw[j,l]
            c,s=np.cos(phi),np.sin(phi)
            q,p=c*q+s*p,c*p-s*q
            p=p-.5*h*theta0*(adj@q)
    T,L,H,E=_actual(dw,theta0)
    pred=[]
    x=x_init.copy()
    for j in range(K):
        pred.append(H[j]@x+E[j]@eta[j].ravel())
        x=T[j]@x+L[j]@eta[j].ravel()
    out["two_half_kicks"]=float(abs(np.ravel(obs)-np.ravel(pred)).max())
    assert out["two_half_kicks"]<1.e-11
    return out


def _mark_check():
    # A thermal innovation in a direction removed by the frozen period carrier.
    j=15
    t=2*np.arange(P)
    impulse=np.sin(omega*(t-j))*(t>j)
    perp=impulse-C@(C.T@impulse/(P/2))
    w=perp/np.linalg.norm(perp)
    g,F,nu,delta,sigma=.21,.72,1.22,.6,.022
    expected=np.sqrt(4*g*F*tau/S)*np.linalg.norm(perp)
    std=np.sqrt(P)*sigma
    rows=[]
    for K in (4,8,16,32,64,128,256,512,1024,2048):
        h=tau/(K*S)
        a=np.exp(-2*g*h)
        b=np.sqrt(F*(-np.expm1(-4*g*h)))
        cs=np.exp(-nu**2*h/2)*np.exp(1j*(omega+delta*h))
        q=p=0.
        signal=[]
        for step in range(S):
            if step%2==0:signal.append(q)
            p=a*p+b*(step==j)
            q,p=cs.real*q+cs.imag*p,cs.real*p-cs.imag*q
        rows.append(dict(periods=K,shift=float(np.sqrt(K)*(w@signal))))
    return dict(mark=j,w=w.tolist(),gamma=g,force=F,speed=nu,detune=delta,sigma=sigma,
                carrier_annihilation=float(np.linalg.norm(C.T@w)),
                limit_shift=float(expected),limit_std=float(std),
                standardized=float(expected/std),
                limit_tv_lower=float(2*ndtr(expected/(2*std))-1),levels=rows)


def _avg_cov(t,s):
    """Covariance E[u(t) conj u(s)] under the default independent node priors."""
    from scipy.special import erf,exprel
    u=np.abs(np.asarray(t)-np.asarray(s))
    z=np.sqrt(.5*u)
    clock=np.divide(np.sqrt(np.pi)*(erf(1.75*z)-erf(.5*z)),2*1.25*z,
                    out=np.ones_like(z),where=z!=0.)
    def damp(t):return np.exp(-.055*t)*exprel(-.165*t)
    return clock*np.sinc(1.3*u/np.pi)*(.465*damp(u)+.685*damp(u+2*np.minimum(t,s)))


def quadratic_filter(times,order=48):
    """R,D,W,information for independent default node priors in node_physics.

    Observations are complex demodulated z=(q-ip)/sqrt(2), with each real
    noise component of variance sigma**2. The edge score is
    imag(Y_i @ W @ Y_j.conj()) for one pair of row vectors.
    """
    t=np.asarray(times,dtype=float)
    if t.ndim!=1 or len(t)<2 or not np.all(np.isfinite(t)) or t[0]<0 or np.any(np.diff(t)<=0):
        raise ValueError("times must be strictly increasing and nonnegative")
    v=(.018**2+.018*.16+.16**2)/3
    R=_avg_cov(t[:,None],t[None,:])+2*v*np.eye(len(t))
    g,w=np.polynomial.legendre.leggauss(order)
    U=np.zeros_like(R)
    for a,ta in enumerate(t):
        cuts=np.r_[0.,t[(0<t)&(t<ta)],ta]
        if ta==0.:continue
        ds=.5*np.diff(cuts)
        s=(cuts[:-1,None]+(g+1)*ds[:,None]).ravel()
        weights=(w*ds[:,None]).ravel()
        f=_avg_cov(ta-s,0.)/1.15
        U[a]=(weights*f)@_avg_cov(s[:,None],t[None,:])
    D=U-U.T
    W=np.linalg.solve(R,np.linalg.solve(R,D).T).T
    W=.5*(W-W.T)
    info=.5*np.sum(W*D)
    return R,D,W,float(info)


def _discrete_pair_moments(K,order=5):
    """Integrate exact empty-node moments and the physical edge tangent, no clocks observed."""
    # Four period-start observation times 0, 1/4, 1/2, 3/4.
    if K%4:raise ValueError("Use a multiple of four periods")
    times=np.arange(4)*.25
    starts=(times*K).astype(int)*S
    obs=(starts[:,None]+2*np.arange(P)).ravel()
    length=obs[-1]+1
    h=1./(K*S)
    x,w=np.polynomial.legendre.leggauss(order)
    prior=[.1375+.0825*x,1.125+.625*x,1.3*x]
    g,nu,delta=[a.ravel() for a in np.meshgrid(*prior,indexing="ij")]
    weight=np.einsum("i,j,k->ijk",w,w,w).ravel()/8
    a=np.exp(-2*g*h)
    b2=.465*(1.-a*a)
    phi=omega+delta*h
    z=np.exp(-.5*nu**2*h)
    c=z*np.cos(phi)
    s=z*np.sin(phi)
    c2=z**4*np.cos(2*phi)
    s2=z**4*np.sin(2*phi)
    # First row of M^u and first column of Cov(q,-p) at microstep u.
    row=np.empty((length,len(g),2));cov=np.empty_like(row)
    u=np.ones_like(g);v=np.zeros_like(g)
    qq=np.full_like(g,1.15);qv=np.zeros_like(g);vv=qq
    for j in range(length):
        row[j,:,0]=u;row[j,:,1]=v
        cov[j,:,0]=qq;cov[j,:,1]=qv
        u,v=c*u+s*v,a*(-s*u+c*v)
        vs=a*a*vv+b2
        su=qq+vs;di=c2*(qq-vs)-s2*(2*a*qv)
        qq,qv,vv=.5*(su+di),.5*s2*(qq-vs)+c2*a*qv,.5*(su-di)
    lag=np.arange(length)[:,None]-obs
    low=np.minimum(np.arange(length)[:,None],obs)
    idx=np.abs(lag)
    col=np.zeros_like(lag,dtype=float)
    # Work one lag column at a time to keep working memory independent of record count.
    for k in range(len(obs)):
        mat=row[idx[:,k]]*cov[low[:,k]]
        col[:,k]=(mat[:,:,0]+mat[:,:,1])@weight
    impulse=row[:,:,1]@weight
    tangent=impulse[np.maximum(0,-lag)].T*h
    tangent[:,0]*=.5
    cross=tangent@col
    cross=cross+cross.T
    noise=P*(.018**2+.018*.16+.16**2)/3
    C0=col[obs]+noise*np.eye(len(obs))
    H=np.kron(np.eye(4),np.sqrt(2)/P*np.exp(-2j*np.arange(P)*omega)[None,:])
    R=H@C0@H.conj().T
    pseudo=H@C0@H.T
    D=2.*(H@cross@H.conj().T).imag
    R0,D0,W,I=quadratic_filter(times)
    slope=.5*np.sum(W*D)
    var=.5*np.real(np.einsum("ab,cd,ac,db",W,W,R,R)
                   -np.einsum("ab,cd,ac,bd",W,W,pseudo,pseudo.conj()))
    return dict(K=K,prior_order=order,max_abs_R=float(abs(R-R0).max()),
                max_abs_D=float(abs(D-D0).max()),max_abs_pseudo=float(abs(pseudo).max()),
                slope=float(slope),variance=float(var),eff_info=float(slope*slope/var),
                target=I)


def _filter_checks():
    rows=[]
    for count in (2,3,4,5,9,17,33):
        t=np.linspace(0.,1.,count)
        R,D,W,I=quadratic_filter(t)
        rows.append(dict(times=t.tolist(),information=I,
                         error=float(np.max(abs(R@W@R-D)))))
    R,D,W,I=quadratic_filter([0,.4])
    witness=dict(R=R.tolist(),D=D.tolist(),W=W.tolist(),info=I)
    chk=[_discrete_pair_moments(K,5) for K in (4,8,16,32,64,128)]
    high=_discrete_pair_moments(32,7)
    return dict(grids=rows,witness_0_04=witness,
                slow_quadratic_filter_on_physical_moments=chk,quadrature_check=high)


def _force_variance_checks():
    """Exact null moments for the first-order heat labels, for three potentials."""
    from math import comb,factorial
    from functools import lru_cache
    gg=np.array([.16,.092])
    FF=np.array([.52,.41])
    dd=np.array([0.,.6])
    duration=.72
    pri=np.array([(1.85**(j+1)-.45**(j+1))/((j+1)*1.4) for j in range(4)])
    mono=[(a,m-a) for m in (0,2,4,6) for a in range(m+1)]
    def trig(p,q,phi,var):
        return np.real(sum(comb(p,i)*comb(q,j)*(-1)**j*
                           ((k==0) if var is None else np.exp(1j*k*phi-.5*k*k*var))
                           for i in range(p+1) for j in range(q+1)
                           for k in [p+q-2*i-2*j])/(2.**p*(2j)**q))
    start=np.array([trig(p,q,0.,None)*2**((p+q)//2)*pri[(p+q)//2] for p,q in mono])
    def moments(K,i,freq):
        h=duration/(S*K)
        a=np.exp(-2*gg[i]*h)
        b2=FF[i]*(-np.expm1(-4*gg[i]*h))
        @lru_cache(None)
        def rotation(p,q):
            return trig(p,q,freq*omega+dd[i]*h,(.65*freq)**2*h)
        T=np.zeros((len(mono),len(mono)))
        for row,(p,q) in enumerate(mono):
            for j in range(p+1):
                for k in range(q+1):
                    val=comb(p,j)*comb(q,k)*(-1)**j*rotation(p-j+k,j+q-k)
                    for l in range((j+k)//2+1):
                        idx=mono.index((p+q-j-k,j+k-2*l))
                        nrm=factorial(2*l)/(2**l*factorial(l))
                        T[row,idx]+=val*comb(j+k,2*l)*nrm*b2**l*a**(j+k-2*l)
        out=np.empty((K*S,len(mono)))
        out[0]=start
        for t in range(1,K*S):out[t]=T@out[t-1]
        mult=np.full(K*S,h*h*a*a/b2)
        mult[0]*=.25
        return out[:,[mono.index((j,0)) for j in (0,2,4,6)]],mult
    def radial(mu,power,var):
        return np.array([sum(comb(k,l)**2*factorial(l)*var**l*power**(k-l)*mu[k-l]
                             for l in range(k+1)) for k in range(4)])
    def averaged(m,K=None):
        val=np.zeros(2)
        if K is None:
            t,w=np.polynomial.legendre.leggauss(40)
            t=(1+t)*duration/2
            w=w*duration/2
        else:
            step=duration/K
            t=np.arange(K)*step
            w=np.full(K,step)
            state=np.stack([pri,pri])
        for s,dt in zip(t,w):
            if K is None:
                state=np.array([radial(pri,np.exp(-2*g*s),F*(-np.expm1(-2*g*s)))
                                for g,F in zip(gg,FF)])
            val+=dt*2.**(-m-1)*np.array([m*m*state[0,m-1]*state[1,1],state[0,m]])/(gg*FF)
            if K is not None:
                state=np.array([radial(u,abs(1+step*(-g+1j*w0))**2,2*g*F*step)
                                for u,g,F,w0 in zip(state,gg,FF,dd)])
        return val
    rows=[]
    rng=np.random.default_rng(1370000045)
    for m in (1,2,3):
        ratios=np.array([1./comb(2*m-2,m-1),2./comb(2*m,m)])
        angles=np.arange(S)*omega
        p=rng.uniform(-np.pi,np.pi,(32,2))
        q1=np.cos(angles+p[:,0,None])
        q2=np.cos(m*angles+p[:,1,None])
        errors=[]
        for f,r,k in zip((m*q1**(m-1)*q2,q1**m),ratios,(1,m)):
            part=2*abs((f*np.exp(-1j*k*angles)).mean(1))**2/(f*f).mean(1)
            errors.append(float(abs(part-r).max()))
        assert max(errors)<1.e-12
        limit=averaged(m)
        target=float(limit.sum()/(limit/ratios).sum())
        levels=[]
        for K in (12,24,48,96,192):
            e1,u1=moments(K,0,1)
            e2,u2=moments(K,1,m)
            physical=np.array([u1@(m*m*e1[:,m-1]*e2[:,1]),u2@e1[:,m]])
            avg=averaged(m,K)
            levels.append(dict(K=K,physical=physical.tolist(),average=avg.tolist(),
                               ratio=float(avg.sum()/physical.sum())))
        rows.append(dict(m=m,ratio_by_force=ratios.tolist(),max_force_error=errors,
                         physical_limit=(limit/ratios).tolist(),average_limit=limit.tolist(),
                         limiting_ratio=target,levels=levels))
        assert abs(levels[-1]["ratio"]-target)<.002
    return dict(slow_time=duration,independent_clocks=True,low_clock_speed=.65,
                gamma=gg.tolist(),force=FF.tolist(),detuning=dd.tolist(),
                initial_action_moments=pri.tolist(),results=rows)


def _run():
    from time import perf_counter
    start=perf_counter()
    diagnostics=_checks()
    mark=_mark_check()
    print(diagnostics,mark["standardized"],flush=True)
    records=[]
    maxK=128
    for rep in range(8):
        rng=np.random.default_rng(1370000010+rep)
        fine=rng.standard_normal((maxK*S,n))*np.sqrt(tau/(maxK*S))
        for K in (4,8,16,32,64,128):
            dw=fine.reshape(K,S,maxK//K,n).sum(2)
            for view in (["frame","raw"] if K<=32 and rep<4 else ["frame"]):
                a=_params(dw,"actual",view)
                for mode in ["average","frozen"]:
                    b=_params(dw,mode,view)
                    records.append(dict(rep=rep,K=K,view=view,mode=mode,**_compare(a,b,K)))
        print("clock path",rep,round(perf_counter()-start,2),flush=True)
    keys=list(records[0])[4:]
    aggregate=[]
    for K in (4,8,16,32,64,128):
        for view in ("frame","raw"):
            for mode in ("average","frozen"):
                group=[e for e in records if (e["K"],e["view"],e["mode"])==(K,view,mode)]
                if not group:continue
                vals={key:float(np.mean([e[key] for e in group])) for key in keys}
                aggregate.append(dict(K=K,view=view,mode=mode,reps=len(group),**vals))
    results=dict(tau=tau,S=S,P=P,n=n,theta=theta0,seed_check=1370000000,
                 seeds=[1370000010,1370000017],
                 gamma=gamma.tolist(),force=force.tolist(),speed=speed.tolist(),
                 detune=detune.tolist(),sigma=sense.tolist(),x_init=x_init.tolist(),
                 derivatives=diagnostics,marked_counterexample=mark,quadratic=_filter_checks(),
                 label_variance=_force_variance_checks(),
                 conditional_mean_results=aggregate,conditional_individual=records)
    dest=Path(__file__).resolve().parent/"results"/"slow_limit_check.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    _run()
