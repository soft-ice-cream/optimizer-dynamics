"""Scalar normal response, independent phase check, and unfrozen two-dimensional test."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
from itertools import product
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

OUT=Path(__file__).resolve().parent/'out'
ETA=.01
T=800
N=8000


def save(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/f'scalar_{name}.csv').open('w',newline='',encoding='utf8') as f:
        obj=csv.DictWriter(f,fieldnames=list(rows[0]))
        obj.writeheader()
        obj.writerows(rows)


def moments(m,beta=.9,eta=ETA,a=2.,b=1.):
    assert m>=2 and 0<=beta<1 and 0<eta*a<2*(1+beta)
    A=1+beta-eta*a
    r=np.empty(m)
    rho=np.empty(m)
    r[0]=rho[0]=1.
    r[1]=A
    rho[1]=A/(1+beta)
    for j in range(2,m):
        r[j]=A*r[j-1]-beta*r[j-2]
        rho[j]=A*rho[j-1]-beta*rho[j-2]
    w=np.arange(m-1,0,-1,dtype=float)/(m*(m-1))
    vi=eta*b*b*(1+beta)/(a*(1-beta)*(2*(1+beta)-eta*a))
    return vi,vi*(1-2*w@rho[1:]),eta*b*(w@r[:-1])


def epoch_check(m,beta,eta,a,b):
    """Lift the recursion to an entire epoch and propagate prefix moments."""
    A=np.array([[1+beta-eta*a,-beta],[1.,0.]])
    d=np.array([-eta*b,0.])
    P=np.eye(2)
    u=np.zeros(2)
    M=np.zeros((2,2))
    blocks=[]
    for _ in range(m):
        Q=(m*M-np.outer(u,u))/(m-1)
        blocks.append((P,Q,-u[0]/(m-1)))
        e=P@d
        M+=np.outer(e,e)
        u+=e
        P=A@P
    S=solve_discrete_lyapunov(P,(m*M-np.outer(u,u))/(m-1))
    vi=solve_discrete_lyapunov(A,np.outer(d,d))[0,0]
    v=np.mean([(F@S@F.T+Q)[0,0] for F,Q,c in blocks])
    c=np.mean([c for F,Q,c in blocks])
    return vi,v,c


def checks():
    errs=[]
    for m,beta,eta,s in product((2,3,4,7,8,16,64,128),(.0,.5,.9,.99),(.005,.01,.15),(-.5,0.,.7)):
        args=(m,beta,eta,2+np.sin(s),1-.1*np.sin(s))
        z=np.asarray(moments(*args))
        e=np.asarray(epoch_check(*args))
        errs.append(np.max(np.abs(z/e-1)))
    print('Phase-Lyapunov checks',len(errs),'max relative error',max(errs))
    assert max(errs)<1e-8
    rows=[]
    for beta,a in ((.9,2.),(.99,2.),(.9,200.)):
        for m in [*range(2,101),128,256,512,1000,1024]:
            vi,v,c=moments(m,beta,ETA,a)
            g=.5*v-.1*c
            rows.append(dict(m=m,beta=beta,eta=ETA,a=a,V_iid=vi,V_rr=v,C_rr=c,V_ratio=v/vi,
                      normal=.5*v,mixed=-.1*c,gradient=g,frozen_drift=-ETA*g/(1-beta)))
            if m==4 and a==200.:
                np.testing.assert_allclose([vi,v,c],epoch_check(m,beta,ETA,a,1.),rtol=1e-9)
    save('frozen',rows)


def rollout(m,beta,sampler,eta=ETA):
    """Start from rest at s=y=0. Direct updates, independent random streams for each row."""
    seed=871300+10000*(sampler=='iid')+100*m+int(round(beta*100))
    rng=np.random.default_rng(seed)
    atoms=np.zeros(m)
    k=m//2
    atoms[:k]=np.sqrt(m/(2*k))
    atoms[k:2*k]=-atoms[0]
    np.testing.assert_allclose([atoms.mean(),np.mean(atoms**2)],[0.,1.],atol=1e-14)
    s,y,vs,vy,direct,normal,mixed=np.zeros((7,N))
    alpha=eta/(1-beta)
    for step in range(T):
        if step%m==0:
            if sampler=='rr':
                draws=rng.permuted(np.broadcast_to(atoms,(N,m)),axis=1)
            else:
                draws=rng.choice(atoms,(N,m))
        sig=draws[:,step%m]
        phase=np.sin(s)
        da=np.cos(s)
        gn=.5*da*y*y
        gm=-.1*da*sig*y
        gy=(2+phase)*y+(1-.1*phase)*sig
        vs=beta*vs-eta*(gn+gm)
        vy=beta*vy-eta*gy
        s+=vs
        y+=vy
        direct-=eta*gm
        coeff=-alpha*(1-beta**(T-step))
        normal+=coeff*gn
        mixed+=coeff*gm
    np.testing.assert_allclose(s,normal+mixed,atol=5e-13,rtol=5e-13)
    vi,v,c=moments(m,beta,eta)
    v0,c0=(v,c) if sampler=='rr' else (vi,0.)
    drift=-alpha*(.5*v0-.1*c0)
    se=s.std(ddof=1)/np.sqrt(N)
    return dict(m=m,beta=beta,eta=eta,sampler=sampler,N=N,T=T,seed=seed,complete_epochs=T//m,
                extra_steps=T%m,frozen_drift=drift,mean_s=s.mean(),se_s=se,mean_step=s.mean()/T,
                lo_step=(s.mean()-1.96*se)/T,hi_step=(s.mean()+1.96*se)/T,
                normal_step=normal.mean()/T,mixed_step=mixed.mean()/T,direct_step=direct.mean()/T,
                z_mixed_step=direct.mean()/((1-beta)*T),max_balance_err=abs(s-normal-mixed).max())


def main():
    checks()
    cases=[(2,.9,'iid'),(7,.9,'iid'),(2,.9,'rr'),(4,.9,'rr'),(6,.9,'rr'),(7,.9,'rr'),(8,.9,'rr'),
           (64,.9,'rr'),(2,.99,'rr'),(2,.99,'rr',.001)]
    rows=[]
    for args in cases:
        row=rollout(*args)
        print(*args,'s, per-step and MC interval:', *(f'{row[k]:.7g}' for k in
                ('mean_s','mean_step','lo_step','hi_step')),flush=True)
        rows.append(row)
    save('paths',rows)


if __name__=='__main__':
    main()
