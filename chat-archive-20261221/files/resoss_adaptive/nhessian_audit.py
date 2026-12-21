"""Dense independent checks of the empty-graph oscillator score, Hessian and input bound.

All test data are generated locally. No fitting. CPU-only.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from itertools import product,combinations
from pathlib import Path
import json
import csv
import numpy as np
from scipy.special import logsumexp
import node_physics as phys

ROOT=Path(__file__).resolve().parent/"results"
ROOT.mkdir(exist_ok=True)
SEED=1200000000
S=32
P=16


def save(name,x):
    (ROOT/("nhessian_"+name+".json")).write_text(json.dumps(x,indent=2,ensure_ascii=False,
        allow_nan=False,default=lambda a:a.tolist() if hasattr(a,"tolist") else str(a)),encoding="utf8")


def rows(name,x):
    with (ROOT/("nhessian_"+name+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]))
        w.writeheader()
        w.writerows(x)


def gauss(y,m,V):
    L=np.linalg.cholesky(V)
    z=np.linalg.solve(L,(y-m)[...,None])[...,0]
    return -.5*np.sum(z*z,axis=-1)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)


def free_map(q0,p0,a,b,theta):
    """Path q = mu + F xi. Each column is one heat innovation."""
    T=len(theta)
    q,p=np.zeros((2,T+1))
    q[0]=q0;p[0]=p0
    history=[]
    for t,(c,s) in enumerate(zip(np.cos(theta),np.sin(theta))):
        history.append(q.copy())
        p=a*p
        p[t+1]+=b
        q,p=c*q+s*p,c*p-s*q
    z=np.asarray(history)
    return z[:,0],z[:,1:]


def single(x,theta,y):
    q0,p0,a,b,sigma,h=x
    T=len(theta)
    mu,F=free_map(q0,p0,a,b,theta)
    G=F[::2];R=P*sigma**2
    V=G@G.T+R*np.eye(len(y))
    rr=np.linalg.solve(V,y-mu[::2])
    xi=G.T@rr
    Xi=np.eye(T)-G.T@np.linalg.solve(V,G)
    c=np.full(T,a*h/b)
    c[0]*=.5;c[-2:]=0.
    C=np.diag(c)
    map_r=np.vstack([F,-C])
    mean=np.r_[mu+F@xi,-C@xi]
    cov=map_r@Xi@map_r.T
    D=np.diag(np.r_[c*c,np.zeros(T)])
    top=C@G.T@np.linalg.solve(V,G)@C
    cross=C@Xi@F.T
    J=np.roll(np.eye(2*T),T,axis=0)
    Kstable=np.block([[top,cross],[cross.T,-F@Xi@F.T]])
    assert np.max(abs(Kstable-(D-J@cov@J)))<1.e-12
    return gauss(y,mu[::2],V),mean,cov,D,Kstable


def combine(branches):
    ll,means,covs,Ds,Ks=[np.asarray(x) for x in zip(*branches)]
    w=np.exp(ll-logsumexp(ll))
    mu=w@means
    centered=means-mu
    spread=centered.T@(centered*w[:,None])
    C=(w[:,None,None]*covs).sum(0)+spread
    D=(w[:,None,None]*Ds).sum(0)
    J=np.roll(np.eye(len(mu)),len(mu)//2,axis=0)
    K=D-J@C@J
    K2=(w[:,None,None]*Ks).sum(0)-J@spread@J
    assert abs(K-K2).max()<1.e-11
    return mu,C,D,K,w


def edge_formula(nodes):
    E=list(combinations(range(len(nodes)),2))
    hlen=len(nodes[0][0])
    J=np.roll(np.eye(hlen),hlen//2,axis=0)
    m=np.stack([x[0] for x in nodes])
    K=np.stack([x[3] for x in nodes])
    s=np.array([m[i]@J@m[j] for i,j in E])
    H=np.zeros((len(E),len(E)))
    for e,(i,j) in enumerate(E):
        H[e,e]=-m[j]@K[i]@m[j]-m[i]@K[j]@m[i]+np.trace(K[i]@J@K[j]@J)
        for f in range(e):
            if len(set(E[e])&set(E[f]))!=1:continue
            k=(set(E[e])&set(E[f])).pop()
            r=(set(E[e])-{k}).pop()
            t=(set(E[f])-{k}).pop()
            H[e,f]=H[f,e]=-m[r]@K[k]@m[t]
    return s,H


def adjacency(n):
    i,j=np.triu_indices(n,1)
    A=np.zeros((len(i),n,n))
    A[np.arange(len(i)),i,j]=A[np.arange(len(i)),j,i]=1.
    return A


def split_jets(x,angles,y):
    """Differentiate the original two half-kicks, both mean and covariance.

    Uses no path likelihood, conditional labels or merged-kick formula.
    """
    q0,p0,a,b,sigma,h=x
    n=len(q0);T=len(angles);W=adjacency(n);d=len(W)
    q=np.zeros((n,n*T+1));p=q.copy()
    q[:,0]=q0;p[:,0]=p0
    q1=np.zeros((d,)+q.shape);p1=q1.copy()
    q2=np.zeros((d,d)+q.shape);p2=q2.copy()
    out=[];one=[];two=[]
    for t in range(T):
        if t%2==0:
            out.append(q);one.append(q1);two.append(q2)
        for side in range(2):
            d1=W@q
            d2=W[:,None]@q1[None]
            p1=p1-.5*h*d1
            p2=p2-.5*h*(d2+d2.swapaxes(0,1))
            if side==1:break
            p=a[:,None]*p
            p[np.arange(n),1+t*n+np.arange(n)]+=b
            p1=a[:,None]*p1;p2=a[:,None]*p2
            c=np.cos(angles[t])[:,None];s=np.sin(angles[t])[:,None]
            q,p=c*q+s*p,c*p-s*q
            q1,p1=c*q1+s*p1,c*p1-s*q1
            q2,p2=c*q2+s*p2,c*p2-s*q2
    z=np.concatenate(out,axis=-2)
    z1=np.concatenate(one,axis=-2)
    z2=np.concatenate(two,axis=-2)
    mean,F=z[:,0],z[:,1:]
    dm,B=z1[...,0],z1[...,1:]
    ddm,C=z2[...,0],z2[...,1:]
    V=F@F.T+np.diag(np.tile(P*sigma**2,T//2))
    V1=B@F.T
    V1=V1+V1.swapaxes(-2,-1)
    V2=C@F.T+B[:,None]@B.swapaxes(-1,-2)[None]
    V2=V2+V2.swapaxes(-2,-1)
    obs=y.T.ravel()
    inv=np.linalg.inv(V)
    r=inv@(obs-mean)
    def contraction(Q):
        return np.einsum("...ij,ij->...",Q,np.outer(r,r)-inv)
    score=dm@r+.5*contraction(V1)
    X=dm+(V1@r)
    Z=inv@V1
    hess=ddm@r+.5*contraction(V2)-X@inv@X.T+.5*np.einsum("aij,bji->ab",Z,Z)
    return gauss(obs,mean,V),score,hess


def mix_jets(jets):
    ll,d,H=[np.asarray(z) for z in zip(*jets)]
    prob=np.exp(ll-logsumexp(ll))
    grad=prob@d
    centered=d-grad
    return logsumexp(ll)-np.log(len(ll)),grad,(prob[:,None,None]*H).sum(0)+centered.T@(prob[:,None]*centered)


def all_graphs(x,angles,y,As,lam):
    """Direct Gaussian marginal log densities for all candidate graphs."""
    q0,p0,a,b,sigma,h=x
    n=len(q0);T=len(angles)
    q=np.zeros((len(As),n,1+n*T));p=q.copy()
    q[...,0]=q0;p[...,0]=p0
    obs=[]
    for t in range(T):
        if t%2==0:obs.append(q)
        p=a[:,None]*(p-.5*h*lam*As@q)
        p[:,np.arange(n),1+t*n+np.arange(n)]+=b
        c=np.cos(angles[t])[:,None];s=np.sin(angles[t])[:,None]
        q,p=c*q+s*p,c*p-s*q
        p=p-.5*h*lam*As@q
    z=np.concatenate(obs,axis=-2)
    F=z[...,1:]
    return gauss(y.T.ravel(),z[...,0],F@F.swapaxes(-2,-1)+np.diag(np.tile(P*sigma**2,T//2)))

def small():
    """Four oscillators, 10 position states, two latent parameter regimes per node."""
    n=4;T=10;eps=.06;h=eps/S
    x=phys.parameters(2,n,SEED,eps)
    atoms=phys.randoms(x,SEED+1)
    # Select two overlapping regimes to keep posterior mixture terms numerically visible.
    for key in ("q0","p0"):
        x[key][1]=.85*x[key][0]+.15*x[key][1]
    x["sigma"][:]=np.array([[.095,.087,.091,.09],[.088,.091,.086,.095]])
    y,q=phys.integrate(x,atoms)
    obs=y[0].reshape(n,-1)[:,:T//2]
    pars=np.stack([x[k] for k in ("q0","p0","a","b","sigma")])
    nodes=[];replay=0.;branches=[]
    for i in range(n):
        local=[]
        for k in range(2):
            xp=tuple(pars[:,k,i])+(h,)
            theta=atoms[1][:T,k,i]
            mu,F=free_map(*xp[:4],theta)
            replay=max(replay,abs(mu+F@atoms[0][:T,k,i]-q[k,i,:T]).max())
            local.append(single(xp,theta,obs[i]))
        nodes.append(combine(local));branches.append(local)
    assert replay<1.e-12
    s,H=edge_formula(nodes)
    groups=list(product(range(2),repeat=n))
    def settings(code):
        idx=np.asarray(code)
        return tuple(pars[:,idx,np.arange(n)])+(h,),atoms[1][:T,idx,np.arange(n)]
    jets=[split_jets(*settings(c),obs) for c in groups]
    logz,sd,Hd=mix_jets(jets)
    logq=sum(logsumexp([z[0] for z in local])-np.log(2.) for local in branches)
    E=list(combinations(range(n),2))
    kind=np.array([[2-len(set(a)&set(b)) for b in E] for a in E])
    err=dict(replay=replay,logzero=abs(logq-logz),score=abs(s-sd).max(),
             diagonal=abs(H-Hd)[kind==0].max(),incident=abs(H-Hd)[kind==1].max(),
             disjoint=abs(Hd)[kind==2].max())
    assert max(err.values())<1.e-11
    # Collapse the independent product prior to a single latent bit shared by all nodes.
    _,shared_s,shared_H=mix_jets([jets[0],jets[-1]])
    shared=dict(disjoint_nonzero=abs(shared_H[kind==2]).max(),
                marginal_product_error=abs(shared_s-s).max())
    assert min(shared.values())>1.e-9
    # Forgetting the between-regime spread is also detectable.
    wrong=[]
    for i in range(n):
        vals=list(nodes[i])
        vals[3]=sum(w*v[4] for w,v in zip(vals[-1],branches[i]))
        wrong.append(tuple(vals))
    missed=abs(H-edge_formula(wrong)[1]).max()
    assert missed>1.e-8
    # Independently enumerate the exact finite binary graph posterior.
    edgeprob=.31
    bits=np.array(list(product((0.,1.),repeat=len(E))))
    A=np.einsum("ge,eij->gij",bits,adjacency(n))
    log_prior=(bits*np.log(edgeprob)+(1-bits)*np.log1p(-edgeprob)).sum(1)
    base=np.log(edgeprob/(1-edgeprob))
    h2=np.diag(H)+2*edgeprob*(H.sum(1)-np.diag(H))
    assert abs(h2-np.diag(H)).max()>1.e-7
    def logit(lam):
        lw=log_prior+logsumexp(np.stack([all_graphs(*settings(c),obs,A,lam) for c in groups]),axis=0)
        return np.array([logsumexp(lw[a>0])-logsumexp(lw[a==0]) for a in bits.T])
    profile=[]
    for lm in (1.,.5,.25,.125,.0625,.03125):
        v=logit(lm)
        d0=v-base
        d1=d0-lm*s
        d2=d1-.5*lm*lm*h2
        profile.append(dict(lam=lm,error_0=abs(d0).max(),error_1=abs(d1).max(),error_2=abs(d2).max(),
                        diagonal_only_error=abs(d1-.5*lm*lm*np.diag(H)).max()))
    rows("logit",profile)
    def diff(lm):
        v=logit(lm);w=logit(-lm)
        return (v-w)/(2*lm),(v+w-2*base)/lm**2
    A1,A2=diff(.12);B1,B2=diff(.06)
    err["logit_first"]=abs((4*B1-A1)/3-s).max()
    err["logit_second"]=abs((4*B2-A2)/3-h2).max()
    assert max(err.values())<2.e-9
    save("check",dict(seed=SEED,n=n,steps=T,eps=eps,latent_regimes=len(groups),graphs=len(A),
            posterior_by_node=[e[-1] for e in nodes],outcome_errors=err,
            shared_hidden_regime=shared,missing_spread_error=missed,
            s=s,H=H,second_posterior_coefficient=h2/2,
            K_eigen_ranges=[np.linalg.eigvalsh(q[3])[[0,-1]] for q in nodes]))
    print("matrix and posterior",err,shared,missed,flush=True)

def full():
    L=S*12;d=L//2;omega=2*np.pi/S
    t=np.arange(0,L,2)
    C=np.column_stack([np.cos(omega*t),np.sin(omega*t)])
    H=-np.column_stack([t*np.sin(omega*t),np.sin(omega*t)/np.tan(omega)-t*np.cos(omega*t)])/(2*S)
    def force(i):
        r=np.arange(i)
        if i==0:return np.zeros(2)
        w=np.ones(i);w[0]=.5
        return -(w*np.sin((i-r)*omega))@np.column_stack([np.cos(r*omega),np.sin(r*omega)])/S
    checks={"trig":abs(H-np.array([force(v) for v in t])).max(),
            "carrier":abs(C.T@C-.5*d*np.eye(2)).max()}
    # Compare first and second deterministic response columns with direct Taylor
    # coefficients of the original two half-kick map, including all boundary terms.
    time=np.arange(L)
    V0=np.column_stack([np.cos(omega*time),np.sin(omega*time)])
    lag=time[:,None]-time[None,:]
    conv=-np.sin(omega*lag)*(lag>0)/S
    conv[:,0]*=.5
    first0=conv@V0
    second0=conv@first0
    q=np.zeros((3,2));p=np.zeros_like(q)
    q[0]=[1.,0.];p[0]=[0.,1.]
    seq=[]
    for _ in range(L):
        seq.append(q.copy())
        p[1:]-=.5*q[:-1]/S
        q,p=np.cos(omega)*q+np.sin(omega)*p,np.cos(omega)*p-np.sin(omega)*q
        p[1:]-=.5*q[:-1]/S
    seq=np.array(seq)
    checks["response_first"]=abs(first0-seq[:,1]).max()
    checks["response_second"]=abs(second0-seq[:,2]).max()
    stats=np.column_stack([C,H,second0[::2]])
    rank5=int(np.linalg.matrix_rank(stats[:,:4]))
    rank7=int(np.linalg.matrix_rank(stats))
    assert rank5==4 and rank7==6
    ms=P*(.018**2+.018*.16+.16**2)/3
    inv=1/(P*.018*.16)
    m=1.15
    upper=2*m*inv*np.sum(H**2)
    B={}
    for n in (d,P):
        U=np.kron(np.eye(d//n),C[:n])
        Q=(2/n)*U@U.T
        e2=np.sum((H-Q@H)**2)
        lower=2*m*m/(m+2*ms/d)*(1-2/(d-2))*inv*e2
        B[n]=dict(rank=U.shape[1],energy=e2,loss_lower=lower,fraction_lower=lower/upper)
    vals=[]
    for j in range(8):
        eps=.06/4**j
        x=phys.parameters(1,1,SEED+100,eps)
        eta,angle,noise=phys.randoms(x,SEED+101)
        theta=angle[:,0,0]
        q,p,a,b,sig=[x[k][0,0] for k in ("q0","p0","a","b","sigma")]
        step=x["h"]
        mu,F=free_map(q,p,a,b,theta)
        G=F[::2]
        V=G@G.T+P*sig*sig*np.eye(d)
        c=np.full(L,a*step/b);c[0]*=.5;c[-2:]=0.
        raw=c*c
        smooth=raw*np.sum(G*np.linalg.solve(V,G),axis=0)
        assert np.min(smooth)>=-1.e-12 and np.max(smooth-raw)<1.e-12
        # First position correlation coefficients, averaged analytically over the clock noise
        # conditional on the other node parameters, using the same parameters at each node.
        alpha=np.exp(-.5*x["speed"][0,0]**2*step)
        ss=alpha*np.sin(omega+step*x["delta"][0,0])
        cc=alpha*np.cos(omega+step*x["delta"][0,0])
        first=-step*a*m*(.5*(1+a)*ss*cc+ss*cc)
        vals.append(dict(eps=eps,raw=raw[0]/eps**2,smoothed=smooth[0]/eps**2,
                    second_raw=2*raw[0]**2/eps**4,second_smoothed=2*smooth[0]**2/eps**4,
                    first_moment=first/eps,first_limit=-m*np.sin(2*omega)/S))
        if j==0:
            y,paths=phys.integrate(x,(eta,angle,noise))
            checks["full_replay"]=abs(paths[0,0]-mu-F@eta[:,0,0]).max()
            m1,xi,_,_,K=single((q,p,a,b,sig,step),theta,y.ravel())
            import node_smoother as ns
            mp,up=ns.smooth(y.reshape(1,-1),theta[None],q,p,a,b,sig,step)
            checks["smoother"]=abs(np.concatenate([mp[0],up[0]])-xi).max()
            checks["tail"]=abs(xi[-2:]).max()
            # Coupled simulation with the same independent forcing and clocks.
            # Single-edge first variation projected against independent position samples.
            xx=phys.parameters(1,3,SEED+110,eps)
            atoms=phys.randoms(xx,SEED+111)
            z,allq=phys.integrate(xx,atoms)
            adj=np.array([[[0.,.6,1.],[.6,0.,-.8],[1.,-.8,0.]]])
            tangent=phys.tangent(xx,atoms,adj,allq)
            phase=atoms[1][:,0].T
            pred=np.empty((3,d))
            for k in range(3):
                q0,p0,a0,b0=[xx[key][0,k] for key in ("q0","p0","a","b")]
                _,f=free_map(q0,p0,a0,b0,phase[k])
                wt=np.ones(L);wt[0]=.5;wt[-2:]=0.
                grad=-(a0*step/b0)*wt*(adj[0,k]@allq[0])
                pred[k]=f[::2]@grad
            checks["edge_tangent"]=abs(tangent[0,:,::2]-pred).max()
    rows("variance",vals)
    assert max(checks.values())<1.e-9
    save("projection",dict(seed=SEED+100,steps=L,d=d,mean_R=ms,inverse_R=inv,
           rank_linear_first=rank5,rank_linear_second=rank7,
           full_leading_information_upper=upper,bounds=B,errors=checks))
    print("projection",B,checks,flush=True)


def projected_second():
    """Full 384-step conditional Gaussian example with deterministic initial data and clock.

    Compare the physical Hessian to projected moment expressions, with or without
    the small-epsilon trace correction. Measurements use the same observed vector
    at every epsilon to isolate the deterministic asymptotic orders.
    """
    seed=SEED+200
    n=3;L=S*12;omega=2*np.pi/S
    tt=np.arange(L);lag=tt[:,None]-tt[None]
    V=np.column_stack([np.cos(omega*tt),np.sin(omega*tt)])
    T=-np.sin(omega*lag)*(lag>0)/S
    T[:,0]*=.5;T[:,-2:]=0.
    A=T@V;M=-T.T
    cyc=np.kron(np.eye(L//S),np.linalg.qr(V[:S])[0])
    bases=dict(all_2=np.linalg.qr(V)[0],cycle_24=cyc,
        all_4=np.linalg.qr(np.column_stack([V,A]))[0],
        cycle_26=np.linalg.qr(np.column_stack([cyc,A]))[0])
    summaries={}
    for name,O in bases.items():
        Z=O.T@M@O
        summaries[name]=dict(trace=2*np.trace(Z@Z),tail=np.linalg.norm(A-O@(O.T@A)))
    x=phys.parameters(1,n,seed,.06,constant=True)
    xx=np.column_stack([x['q0'][0],x['p0'][0]])
    obs=xx@V[::2].T+np.sqrt(P)*x['sigma'][0,:,None]*np.random.default_rng(seed+1).normal(size=(n,L//2))
    def hessian(mu,K):
        i,j,k=0,1,2
        p=K.shape[0]//2
        KJ=np.roll(K,p,axis=1)
        trace=np.einsum('ab,ba->',KJ,KJ)
        return -mu[j]@K@mu[k],-mu[i]@K@mu[i]-mu[j]@K@mu[j]+trace
    vals=[]
    for level in range(0,10):
        eps=.06/4**level
        xx0=phys.parameters(1,n,seed,eps,constant=True)
        a,b,sigma=[xx0[key][0,0] for key in ('a','b','sigma')]
        _,F=free_map(0.,0.,a,b,np.full(L,omega))
        G=F[::2]
        rchol=G@G.T+P*sigma**2*np.eye(L//2)
        Z=G.T@np.linalg.solve(rchol,G)
        Xi=np.eye(L)-Z
        c=np.full(L,a*eps/(S*b));c[0]*=.5;c[-2:]=0.
        cross=c[:,None]*(Xi@F.T)
        K=np.block([[c[:,None]*Z*c[None,:],cross],[cross.T,-F@Xi@F.T]])
        m=[]
        for ix in range(n):
            q=xx[ix]
            base=free_map(*q,a,b,np.full(L,omega))[0]
            z=G.T@np.linalg.solve(rchol,obs[ix]-base[::2])
            m.append(np.r_[base+F@z,-c*z])
        m=np.array(m)
        physical=hessian(m,K)
        for name,O in bases.items():
            OO=np.kron(np.eye(2),O)
            out=hessian(m@OO,OO.T@K@OO)
            aerr=out[0]-physical[0]
            derr=out[1]-physical[1]
            corrected=derr-eps**2*summaries[name]['trace']
            vals.append(dict(method=name,eps=eps,incident=aerr/eps**2,diagonal=derr/eps**2,
                 corrected=corrected/eps**2,incident_3=aerr/eps**3,corrected_3=corrected/eps**3))
    for name in ('all_4','cycle_26'):
        grp=[q for q in vals if q['method']==name]
        assert summaries[name]['tail']<1.e-10
        for field in ('incident','corrected'):
            ratio=grp[-2][field]/grp[-1][field]
            assert 3.75<ratio<4.25,(name,field,ratio)
    rows('project_second',vals)
    save('project_spaces',dict(seed=seed,spaces=summaries))
    print('second-order projections',summaries,flush=True)


if __name__=="__main__":
    small()
    full()
    projected_second()
