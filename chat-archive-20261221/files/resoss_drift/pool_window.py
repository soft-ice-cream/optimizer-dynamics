"""Exact covariance for aligned pools, pre-step averages, unit frozen batch variance.
Run with Python + NumPy + SciPy. No network training or data download.
"""
from pathlib import Path
import csv
from functools import lru_cache
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as solve

OUT=Path(__file__).resolve().parent/'out'
OUT.mkdir(exist_ok=True)
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def weights(K):
    j=np.arange(1,K+1,dtype=float)
    k=6*j*(K+1-j)/(K*(K+1)*(K+2))
    u=np.ones(K)/K
    np.testing.assert_allclose(k.sum(),1.)
    np.testing.assert_allclose((k-u)@((j-(K+1)/2)**2),-(K-1)*(K-2)/30,rtol=1e-12,atol=1e-14)
    return np.array([u,k,(j==K).astype(float)])

def block_energy(K,p):
    return (p*p-1)*(5*K*K-4*p*p-4)/(5*K*(K+1)**2*(K+2)**2)

@lru_cache(None)
def system(eta,beta,a):
    F=np.array([[1-eta*a,beta],[-eta*a,beta]])
    u=np.array([-eta,-eta])
    assert 0<=beta<1 and a>0 and 0<eta*a<2*(1+beta)
    return F,u

@lru_cache(None)
def periodic(eta,beta,a,L):
    F,u=system(eta,beta,a)
    c=np.empty((L,2))
    c[0]=u
    for j in range(1,L):c[j]=F@c[j-1]
    c-=c.mean(0)
    return solve(np.linalg.matrix_power(F,L),L/(L-1)*(c.T@c))

def augmented(F,u,L,q,P):
    # Forward state includes all three accumulated readouts. At block end, subtract
    # the covariance of a common kick using the sum of block impulse responses.
    V=np.zeros((5,5));V[:2,:2]=P
    A=np.eye(5); A[:2,:2]=F
    b=np.r_[u,np.zeros(3)]
    for start in range(0,len(q),L):
        W=np.zeros_like(V);s=np.zeros(5)
        for vec in q[start:start+L]:
            A[2:,0]=vec
            V=A@V@A.T
            W=A@W@A.T+np.outer(b,b)
            s=A@s+b
        V+=L/(L-1)*(W-np.outer(s,s)/L)
    return np.diag(V)[2:]

def calc(K,p,eta=.05,beta=.8,a=1.2,m=6,check=True):
    assert K%p==0 and m>=2
    F,u=system(eta,beta,a)
    L=m*p
    w=weights(K)
    v=w[1].reshape(-1,p)
    Q=block_energy(K,p)
    np.testing.assert_allclose(((v-v.mean(1,keepdims=True))**2).sum(),Q,atol=1.e-18,rtol=5e-12)
    q=w.repeat(m,axis=1).T/m
    # Backward coefficients of each independent block.
    h=np.zeros((3,2));c=np.empty_like(q)
    for t in reversed(range(len(q))):
        c[t]=h@u
        h=h@F
        h[:,0]+=q[t]
    c=c.reshape(-1,L,3)
    noise=L/(L-1)*((c-c.mean(1,keepdims=True))**2).sum((0,1))
    alpha=eta/(1-beta)
    z=np.array([1.,beta/(1-beta)])
    gamma=z@solve(F,np.outer(u,u))@z
    out=[]
    for init,P in [('fixed',np.zeros((2,2))),('rr_start',periodic(eta,beta,a,m)),
                   ('own',periodic(eta,beta,a,L))]:
        vals=noise+(h@P*h).sum(1)
        if check:
            test=augmented(F,u,L,q,P)
            np.testing.assert_allclose(vals,test,rtol=2.e-9,atol=2.e-15)
        if K<=2:assert vals[0]==vals[1]
        U,W,Y=vals
        out.append(dict(K=K,p=p,eta=eta,beta=beta,a=a,m=m,start=init,
            uniform=U,kay=W,single=Y,ratio=W/U,delta=W-U,raw_Q=Q,
            criterion_ratio=(alpha**2*m*K*K*Q)/(gamma+(z@P@z)),
            scaled_uniform=U*K*K,scaled_kay=K*W))
    return out

def examples():
    # Same gamma0, gamma1 and S; opposite signs at the same window length.
    u,k,_=weights(8)
    ratios=[]
    for d in ([np.sqrt(2.)],[1.,1.,1.,0.,1.]):
        y=np.diff(np.r_[0.,d,0.])
        assert abs(y.sum())<1e-12 and abs(y@y-4)<1e-12 and abs(y[1:]@y[:-1]+2)<1e-12
        ratios.append(sum(np.convolve(y,k)**2)/sum(np.convolve(y,u)**2))
    np.testing.assert_allclose(ratios,[8/15,236/225])
    print('Same S and lag one, opposite decisions:',ratios)
    for K in (8,16):
        u,k,_=weights(K)
        var=lambda w: np.diff(np.r_[0.,w,0.])@np.diff(np.r_[0.,w,0.])+w@w
        np.testing.assert_allclose(var(k)-var(u),block_energy(K,K)*(1-10/K))
        r=calc(K,1,eta=1.8,beta=.8,a=1.,m=4)[2]['ratio']
        print('K',K,'two noise components',var(k)/var(u),'RR1 special',r)
        assert (r>1)==(K==8)

def main():
    rows=[];deltas=[];curve=[]
    for eta in (.05,.1,.2):
        for K in ((2,4,8,16,32,64,128,256) if eta==.05 else (8,)):
            pats={p:calc(K,p,eta) for p in range(1,K+1)if K%p==0}
            for v in pats.values():rows.extend(v)
            for j,mode in enumerate(('fixed','rr_start','own')):
                rr=pats[1][j]
                for p in sorted({2,K}):
                    pool=pats[p][j]
                    deltas.append(dict(eta=eta,K=K,p=p,start=mode,
                        ratio_rr=rr['ratio'],ratio_pool=pool['ratio'],
                        I_var=rr['delta']-pool['delta'],
                        log_ratio=np.log(rr['ratio'])-np.log(pool['ratio'])))
    for n in (4,8,16,32,64):
        K=n*n
        for p in (n//2,n,2*n,K):
            curve.extend(calc(K,p,check=False))
    for init in ('fixed','own'):
        for p in (32,64,128,4096):
            r=next(t for t in curve if t['K']==4096 and t['p']==p and t['start']==init)
            print(init,p,'ratio %.6g, leading %.6g'%(r['ratio'],r['criterion_ratio']))
    for row in deltas:
        if row['K']==8 and row['start']=='own' and row['p']==2:print(row)
    examples()
    save('pool_exact',rows);save('pool_interaction',deltas);save('pool_scaling',curve)
    print('verified forward and backward covariance in',len(rows),'cases')
if __name__=='__main__':main()
