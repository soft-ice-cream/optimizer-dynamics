"""Validate raw moments by independent quadrature over angle(s), and a real-valued recursion."""
from coframe_proxy import *
from scipy.special import roots_hermitenorm
def normal(order):
    z,w=roots_hermitenorm(order)
    return z,w/np.sqrt(2.*np.pi)
def direct(g,d,exact=True,order=36):
    x,a=normal(order)
    y=g['pos'][0,-1]
    re=stack(y*phasor((d.nu*np.sqrt(d.tau)*x[:,None])*d.freq))
    m=a@re
    H=(re*a[:,None]).T@re
    weights=(a[:,None]*a[None,:]).ravel()
    op=asreal(g['A'],g['B'])[0]
    for k in range(d.K):
        for j in range(S):
            u=(k*S+j)*d.h
            r=d.nu*x[:,None]*np.sqrt(u)
            phase=(r+d.nu*x[None]*np.sqrt(max(d.tau-u,0.))).ravel()
            rot=phasor(phase[:,None]*d.freq)
            w=r.ravel()if exact else np.zeros_like(x)
            for l in range(2):
                fac=d.freq[l]*(2.*np.pi*j/S+w)
                noise=-1j*d.factors[1][l]/np.sqrt(2.)*phasor(-fac)
                v=np.column_stack([noise.real,noise.imag])@op[k,:,2*l:2*l+2].T
                alpha=stack(np.repeat(unstack(v),order,axis=0)*rot)
                H+=(alpha*weights[:,None]).T@alpha
    return m,H
def replay(g,q,d,mode):
    n=len(q['end'])
    delta=np.zeros((n,4))
    mat=asreal(g['P'],g['Q'])
    for j in range(d.K):
        A=mat[:,j]
        noise=q['heat'][:,j]if mode=='exact'else q['static'][:,j]
        M=(np.eye(4)+A)*.5
        delta=(A@delta[:,:,None]+M@stack(noise)[:,:,None])[:,:,0]
    return stack((g['pos'][:,-1]+unstack(delta))*phasor(q['phi'][:,-1,None]*d.freq))
def lab_direct(g,d,exact,order=36):
    op=asreal(g['P'],g['Q'])[0]
    y=stack(g['pos'])[0]
    m=y[0].copy()
    C=np.zeros((4,4))
    a,w=normal(order)
    u=d.nu*np.sqrt(d.tau/d.K)*a
    R=phasor(u[:,None]*d.freq)
    T=asreal(R[:,:,None]*np.eye(2)[None],np.zeros((order,2,2)))
    for k in range(d.K):
        z=y[k+1]+op[k]@(m-y[k])
        D=op[k]@C@op[k].T
        r=T@z
        m=w@r
        V=np.einsum('nij,n->ij',T@D@T.transpose(0,2,1)+outer(r-m,r-m),w)
        # The output impulse covariance is independent of the previous state.
        one=replace(d,K=1,tau=d.tau/d.K)
        A=.5*(np.eye(2)+g['P'][0:1,k:k+1])
        B=.5*g['Q'][0:1,k:k+1]
        h=dict(pos=np.zeros((1,2,2),complex),A=A,B=B)
        C=V+direct(h,one,exact,order)[1]
    return m,C+outer(m,m)
def check():
    rows=[]
    for m in (1,2,3):
        for K,nu in ((1,0.),(1,1.4),(3,.75),(6,1.)):
            s=3600090000+m*10000+K*100+int(10*nu)
            d=Spec(m=m,K=K,nu=nu)
            z,t=conditions(1,s)
            g=prepare(z,t,d)
            e,c=draws(1,d,s+1)
            raw=physical(z,t,e,c,d)
            for mode in ('static','exact'):
                exact=mode=='exact'
                u,v,w=apply(raw,g,d,mode)
                x,y=direct(g,d,exact,80 if m==3 and nu>1. else 48)
                error=abs(u-replay(g,raw,d,mode)).max()
                cov=w-outer(v,v)
                a,b=lab_direct(g,d,exact,80 if m==3 and nu>1. else 48)
                samp,mu,M=laboratory(raw,g,d,'exact'if exact else'start')
                row=dict(m=m,K=K,nu=nu,mode=mode,mean=abs(x-v).max(),moment=abs(y-w).max(),replay=error,
                    lab1=abs(a-mu).max(),lab2=abs(b-M).max(),eig=np.linalg.eigvalsh(cov).min(),
                    lab_eig=np.linalg.eigvalsh(M-outer(mu,mu)).min())
                if nu==0.:
                    assert max(abs(samp-u).max(),abs(v-mu).max(),abs(w-M).max())<1.e-10
                rows.append(row)
        save('coframe_moment_check',rows)
        print(m,{k:max(r[k]for r in rows)for k in ('mean','moment','replay','lab1','lab2')},flush=True)
    assert all(max(v[k]for k in ('mean','moment','replay','lab1','lab2'))<1.e-9 and min(v['eig'],v['lab_eig'])>0. for v in rows)
if __name__=='__main__':check()
