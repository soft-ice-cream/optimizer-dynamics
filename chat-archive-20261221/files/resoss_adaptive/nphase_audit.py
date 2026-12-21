"""Small, CPU-only checks of phase groups and competing coupling-graph samplers.

Run from resoss_adaptive with python -X utf8 -B nphase_audit.py.
Each random draw is a training mother, never a trajectory from an external benchmark.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from itertools import combinations
import json
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent/'results'
ROOT.mkdir(exist_ok=True)
SEED=1180000000
PERFECT={5:(21,(0,1,4,14,16)),10:(91,(0,1,3,9,27,49,56,61,77,81))}


def save(name,rows):
    with (ROOT/("nphase_"+name+".csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(name,data):
    (ROOT/("nphase_"+name+".json")).write_text(
        json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,
               default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x)),encoding="utf8")


def local_progression_free(n,L):
    """Exhaust all cyclic codes up to a rotation and a smallest circular gap.

    Incrementally forbid collisions 2a=b+c of adjacent differences, including
    b=c with a,b opposite. A witness is returned as soon as one is found.
    """
    if L<2*n-1:return None
    forbidden=[[0]*L for _ in range(L)]
    for x in range(L):
        for z in range(L):
            bad=(1<<((2*x-z)%L)) | (1<<((2*z-x)%L))
            for y in range(L):
                if (2*y-x-z)%L==0:bad|=1<<y
            forbidden[x][z]=bad
    def extend(a,available,gap):
        need=n-len(a)
        if not need:return a
        while available.bit_count()>=need:
            v=available&-available
            y=v.bit_length()-1
            if y+need*gap>L:return None
            available^=v
            after=available&~((1<<(y+gap))-1)
            for x in a:after&=~forbidden[x][y]
            if L%2==0:after&=~(1<<((y+L//2)%L))
            result=extend(a+(y,),after,gap)
            if result is not None:return result
        return None
    for gap in range(1,L//n+1):
        available=1<<gap
        if 2*gap<=L-gap:
            available|=(1<<(L-gap+1))-(1<<(2*gap))
        if L%2==0:available&=~(1<<(L//2))
        # Choose this smallest gap first. Omitting it would describe another case.
        if not ((available>>gap)&1):continue
        available&=~((1<<(2*gap))-1)
        available&=~forbidden[0][gap]
        if L%2==0:available&=~(1<<((gap+L//2)%L))
        result=extend((0,gap),available,gap)
        if result is not None:return result
    return None


def walsh(n):
    a=np.ones((1,1))
    while len(a)<n:
        a=np.block([[a,a],[a,-a]])
    return a


def hadamard(n):
    if n==10:
        q=11
        a=np.ones((q+1,q+1))
        res={i*i%q for i in range(1,q)}
        for i in range(q):
            for j in range(q):
                a[i+1,j+1]=1. if (j-i)%q in res else -1.
    else:a=walsh(n)
    assert np.array_equal(a.T@a,len(a)*np.eye(len(a)))
    return a[:,:n]


def cyclic(L,a):
    return 2*np.pi/L*np.outer(np.arange(L),a)


def check_code(phase):
    u=np.exp(1j*phase)
    n=u.shape[1]
    i,j=np.triu_indices(n,1)
    diff=u[:,i]*u[:,j].conj()
    sums=u[:,i]*u[:,j]
    oriented=np.concatenate([diff,diff.conj()],axis=1)
    edge=np.concatenate([np.stack([i,j],axis=1)]*2)
    adj=(edge[:,None,:,None]==edge[None,:,None,:]).any((2,3))
    gram=oriented.conj().T@oriented/len(u)-np.eye(len(edge))
    real=np.column_stack([diff,diff.conj(),sums,sums.conj()])
    # Products of an independent edge's real first-harmonic combinations with the
    # physical signed edge differences. Equal orientation is the desired constant.
    mixed=sums.conj().T@oriented/len(u)
    # For real sine logits, their quadratic term may also have individual node harmonics.
    sq=np.column_stack([u*u,diff*diff,sums*sums])
    return dict(zero=float(abs(diff.mean(0)).max()),
        zero_sine=float(abs(real.mean(0)).max()),
        first_local=float(abs(gram[adj]).max()),
        first_all=float(abs(gram).max()),
        sine_extra=float(abs(mixed).max()),
        sine_square=float(abs(sq.mean(0)).max()))


def codes():
    progressions={}
    rows=[]
    for n in range(2,11):
        for L in range(2*n-1,91):
            a=local_progression_free(n,L)
            if a is not None:break
        assert a is not None
        progressions[n]=(L,a)
        print("cyclic local",n,L,a,flush=True)
        for i in range(n):
            ds=[(a[i]-a[j])%L for j in range(n) if j!=i]
            assert len(set(ds+[(-x)%L for x in ds]))==2*(n-1)
        if n<=6:
            for k in range(2*n-1,L):
                # Independent enumeration at small n, with one point translated to 0.
                for tail in combinations(range(1,k),n-1):
                    c=(0,)+tail
                    bad=any(x!=y and (2*x-y-z)%k==0 for x in c for y in c for z in c)
                    assert bad
        if n not in PERFECT:continue
        q,sid=PERFECT[n]
        assert sorted((x-y)%q for x in sid for y in sid if x!=y)==list(range(1,q))
        full=cyclic(q,sid)
        for name,phase in (("all_same",np.zeros((2,n))),
                       ("distinct",cyclic(n,np.arange(n))),
                       ("sine_cyclic",cyclic(2*n-2,np.arange(n))),
                       ("sine_signs",np.pi*(hadamard(n)<0)),
                       ("incident",cyclic(L,a)),
                       ("sidon",full),
                       ("sidon_global2",np.concatenate([full+b*np.pi/2 for b in range(2)])),
                       ("sidon_global3",np.concatenate([full+b*np.pi/3 for b in range(3)]))):
            vals=check_code(phase)
            rows.append(dict(N=n,name=name,L=len(phase),**vals))
            if name=="sidon":assert max(vals["zero"],vals["first_all"])<1.e-12
            if name=="incident":assert max(vals["zero"],vals["first_local"])<1.e-12
            if name.startswith("sine_"):assert vals["zero_sine"]<1.e-12
            if name=="sidon_global3":assert max(vals.values())<1.e-12
    report("designs",dict(local_cyclic=progressions,perfect=PERFECT,hadamard={i:hadamard(i) for i in (5,10)}))
    save("design_checks",rows)
    return progressions

def incidence(n):
    i,j=np.triu_indices(n,1)
    b=np.eye(n)[:,i]-np.eye(n)[:,j]
    return i,j,b


def logit_moment(k,theta,lam,x,y):
    # Normalized balanced BCE derivative for logit lam*theta*x and labels +/- 1.
    return ((np.tanh(.5*lam*theta*x)-y)*x).mean(axis=-1)/(2*lam)


def small_gradient(progressions):
    """Snapshot at a random time. Velocity has additive noise, phase is measured with error.

    The first rows are exact derivatives of the full scalar, edge-averaged supervised BCE.
    CV1 and CV2 are estimator changes with exactly known expectation corrections.
    """
    seed=SEED+10000
    n=5;M=3072
    i,j,b=incidence(n)
    m=len(i);C=b.T@b
    rng=np.random.default_rng(seed)
    omega=rng.uniform(1.,10.,(M,n))
    chi=rng.uniform(0.,2*np.pi,(M,n))+.25*omega+.2*rng.standard_normal((M,n))
    noise=rng.standard_normal((M,n))
    y0=rng.choice([-1.,1.],(M,m))
    y1=rng.choice([-1.,1.],(M,m))
    phase_err=rng.standard_normal((M,n))
    # Random cut. Keep only crossing target edges but use the whole graph for each path.
    subset=np.argsort(rng.random((M,n)),axis=1)<(n//2)
    crossing=subset[:,i]^subset[:,j]
    inclusion=2*(n//2)*(n-n//2)/(n*(n-1))
    mask=np.where(crossing,-1.,1.)
    ncolors=(i+j)%n
    signs=walsh(n+1)[:,1+ncolors]
    for e in range(m):
        for f in range(e):
            if C[e,f]:assert abs(signs[:,e]@signs[:,f])==0.
    local=cyclic(*progressions[n])
    full=cyclic(*PERFECT[n])
    cyclic5=cyclic(n,np.arange(n))
    zero=np.zeros((1,n))
    rows=[];checks={}
    for phase_sd in (0.,.15):
        delta=phase_sd*(phase_err@b)
        sigma=.8
        z=noise@b
        for name,rot in (("iid",zero),("common_shift",np.array([[0.]*n,[np.pi]*n])),
                         ("distinct",cyclic5),("incident",local),("sidon",full),
                         ("random_cut",zero),("bad_joint_flip",zero),("complement",zero),
                         ("walsh_graph",zero),("incident_complement",np.repeat(local,2,axis=0)),
                         ("graph_difference",zero),("CV1",zero),("CV2",zero)):
            shifted=(chi@b)[:,None,:]+(rot@b)[None,:,:]
            graph=y0[:,None,:]
            if name in ("random_cut","bad_joint_flip"):
                shifted=(chi@b)[:,None,:]+np.stack([np.zeros_like(mask),np.pi*crossing],axis=1)
                graph=np.stack([y0,y0*mask],axis=1) if name=="bad_joint_flip" else graph
            elif name=="complement":graph=np.stack([y0,-y0],axis=1)
            elif name=="graph_difference":graph=np.stack([y0,y1],axis=1)
            elif name=="walsh_graph":graph=graph*signs[None,:,:]
            elif name=="incident_complement":graph=graph*np.tile([1.,-1.],len(local))[None,:,None]
            s=np.sin(shifted)
            h=np.sin(shifted+delta[:,None,:])
            v=.5*((graph+1.)*s)@C
            x0=sigma*z[:,None,:]*h
            x1=v*h
            L=x1.shape[1]
            weight=(crossing/inclusion)[:,None,:] if name=="random_cut" else 1.
            leading=(graph*x0*weight).mean((1,2))
            if name not in ("iid","common_shift","bad_joint_flip","graph_difference","CV1","CV2"):
                assert abs(leading).max()<1e-12
            if name=="bad_joint_flip":
                assert abs(leading-(y0*x0[:,0]).mean(1)).max()<1.e-12
            first_mean=(graph*x1*weight).mean((1,2))
            if name in ("incident","sidon","incident_complement"):
                known=(.5*(y0+1.)*np.cos(delta)).mean(1)
                if name=="incident_complement":known=.5*np.cos(delta).mean(1)
                checks[name+"_"+str(phase_sd)]=abs(first_mean-known).max()
                assert checks[name+"_"+str(phase_sd)]<1.e-12
            for theta in (0.,1.):
                for lam in (.25,.0625,.015625,.00390625):
                    x=x0+lam*x1
                    quad=(x*np.tanh(.5*lam*theta*x)*weight).mean((1,2))/(2*lam)
                    if name=="graph_difference":
                        cross=(.5*(y0-y1)*(x1[:,0]-x1[:,1])).mean(1)
                    elif name in ("CV1","CV2"):
                        cross=first_mean
                        if name=="CV2":
                            # Average free-input curvature and the signed first derivative
                            # exactly over the independent phases and Bernoulli graph.
                            cross=.5*np.cos(delta).mean(1)
                            quad=theta*sigma**2*(z*z).mean(1)/8.+(
                                (x*np.tanh(.5*lam*theta*x)/(2*lam)-theta*x0*x0/4.).mean((1,2)))
                    else:cross=first_mean+leading/lam
                    grad=quad-.5*cross
                    if name in ("iid","complement","incident","sidon"):
                        chk=logit_moment(n,theta,lam,x,graph).mean(1)
                        assert abs(grad-chk).max()<2.e-12
                    rows.append(dict(method=name,L=L,N=n,mothers=M,theta=theta,phase_sd=phase_sd,lam=lam,
                        mean=grad.mean(),se=grad.std(ddof=1)/np.sqrt(M),variance=grad.var(ddof=1),
                        cost_variance=L*grad.var(ddof=1),limit_mean=(theta*sigma**2-np.exp(-phase_sd**2))/4))
    save("gradient",rows)
    report("gradient_audit",dict(seed=seed,errors=checks,exact_phase_0_theta_0={
        "incident":len(local)/(16*m),"sidon":len(full)/(16*m),
        "complement":(2*n-3)/(16*m),"incident_complement":0.,"walsh_graph":len(signs)/(32*m)}))
    print("gradient",len(rows),"rows. Largest exact error",max(checks.values()),flush=True)

def trajectories():
    """Short additive-noise phase recursion with a two-parameter sine/velocity readout.

    This is a controlled weak-coupling check, not a reproduction of NRI or a training run.
    """
    M=384;n=5;steps=6;dt=.1
    rng=np.random.default_rng(SEED+20000)
    i,j,b=incidence(n)
    m=len(i)
    alpha=rng.uniform(0.,2*np.pi,(M,n))
    omega=rng.uniform(1.,10.,(M,n))
    y=rng.choice([-1.,1.],(M,m))
    heat=.15*np.sqrt(dt)*rng.standard_normal((steps,M,n))
    sensor=.18*rng.standard_normal((2,steps,M,n))
    speed=.3*rng.standard_normal((steps,M,n))
    subset=np.argsort(rng.random((M,n)),axis=1)<(n//2)
    crossing=subset[:,i]^subset[:,j]
    p=2*(n//2)*(n-n//2)/(n*(n-1))
    rows=[]
    h8=np.pi*(hadamard(n)<0)
    c5=cyclic(n,np.arange(n))
    c8=cyclic(2*n-2,np.arange(n))
    for method,rot in (("iid",np.zeros((1,n))), ("distinct",c5), ("cyclic8",c8),
                       ("hadamard",h8),("fixed_sensor",h8),("random_cut",np.zeros((2,n))),
                       ("complement",np.zeros((2,n)))):
        L=len(rot)
        chi0=alpha[:,None,:]+rot
        shifts=rot[None,:,:]
        labels=y[:,None,:]
        weights=1.
        if method=="random_cut":
            shifts=np.pi*np.stack([np.zeros_like(subset),subset],axis=1)
            chi0=alpha[:,None,:]+shifts
            weights=(crossing/p)[:,None,:]
        if method=="complement":
            labels=np.stack([y,-y],axis=1)
        graph=.5*(labels+1.)
        for lam in (0.,.125,.03125,.0078125,.001953125):
            chi=chi0
            s=[];r=[]
            for t in range(steps):
                drift=lam*(graph*np.sin(chi@b))@b.T
                vel=drift+speed[t,:,None,:]
                err=sensor[0,t,:,None,:]
                if method!="fixed_sensor":
                    err=np.cos(shifts)*err+np.sin(shifts)*sensor[1,t,:,None,:]
                s.append(np.sin(chi)+err)
                r.append(vel@b)
                chi=chi+dt*(omega[:,None,:]+drift)+heat[t,:,None,:]
            s=np.asarray(s);r=np.asarray(r)
            anchor=s[:-1,...,i]*s[1:,...,j]-s[:-1,...,j]*s[1:,...,i]
            a=.7;v=.8
            z=np.tanh(a*r[:-1])
            f=v*np.mean(anchor*z,axis=0)
            df=np.stack([v*np.mean(anchor*(1-z*z)*r[:-1],axis=0),np.mean(anchor*z,axis=0)],axis=-1)
            coeff=(np.tanh(lam*f/2.)-labels)*weights
            raw=.5*(coeff[...,None]*df).mean((1,2))
            grad=raw/lam if lam else raw
            if lam==0 and method in ("cyclic8","hadamard","random_cut","complement"):
                assert abs(raw).max()<1.e-12
            rows.append(dict(method=method,L=L,N=n,mothers=M,lam=lam,
                zero_max=float(abs(raw).max()) if not lam else "",
                cost_variance=L*np.var(grad,axis=0,ddof=1).sum() if lam else "",
                mean_1=grad[:,0].mean() if lam else "",mean_2=grad[:,1].mean() if lam else ""))
    save("trajectory",rows)
    print("trajectory",len(rows),"rows",flush=True)


if __name__=="__main__":
    p=codes()
    small_gradient(p)
    trajectories()
