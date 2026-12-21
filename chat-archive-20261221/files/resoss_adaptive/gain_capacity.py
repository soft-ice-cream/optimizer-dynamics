"""Measure the conditional approximation error that a hypothetical perfect network
could remove by adding fixed degree Legendre terms to a cheap working density.
The teacher here is a numerical approximation. This is not a Bayes upper bound.
"""
from common import *
from gainlocal_integral import logdensity,grid,prepare
from gainlocal import equation
from gainlearn_data import path,CAND
from period_store import load
from duo_moments import fields
from posterior_gate import AMP
from scipy.special import logsumexp,softmax
def likelihood(z,t):
    x,y=t.T
    P=np.stack([np.ones_like(x),x,y,-.5*x*x,-x*y,-.5*y*y])
    r=z[:,:,:6].reshape(-1,6)@P
    return logsumexp(r.reshape(len(z),z.shape[1],-1),axis=1)
def normalize(a):return a-logsumexp(a,axis=1,keepdims=True)
def project(a,target,P,reg=1.e-5,steps=8):
    n,d=len(a),P.shape[1]
    mu=target@P
    b=np.zeros((n,d))
    eye=reg*np.eye(d)
    for _ in range(steps):
        logit=a+b@P.T
        q=softmax(logit,axis=1)
        h=q@P
        V=np.einsum('npk,kl->npl',P.T[None]*q[:,None,:],P,optimize=True)
        V+=eye-h[:,:,None]*h[:,None,:]
        g=h-mu+reg*b
        u=np.linalg.solve(V,g[:,:,None])[:,:,0]
        u/=np.maximum(1.,np.sqrt(np.sum(u*g,1))/.75)[:,None]
        # Backtracking step for the regularized convex problem.
        for j in range(14):
            val=logsumexp(logit-u@P.T,axis=1)-logsumexp(logit,axis=1)+(u*mu).sum(1)+.5*reg*(u*(u-2.*b)).sum(1)
            bad=val>1.e-11
            if not bad.any():break
            u[bad]*=.5
        u[bad]=0.
        b-=u
        if np.max(abs(u))<1.e-9:break
    return b
def compare(d,m,n=16,length=4096):
    t,w=grid(n)
    P=fields(t,4)[0]
    out=[]
    for i in range(0,length,128):
        sl=slice(i,i+128)
        y=d['obs'][sl];label=d['t'][sl]/AMP
        dense=prepare(equation(y,m,**CAND['dense']))
        cheap=d['z'][sl]
        x=fields(label,4)[0]
        r0=logdensity(cheap,label)
        l0=normalize(likelihood(cheap,t)+np.log(w))
        ld=likelihood(dense,t)+np.log(w);z=logsumexp(ld,axis=1)
        lc=likelihood(cheap,t)+np.log(w);a=logsumexp(lc,axis=1)
        true=ld-z[:,None];p=np.exp(true)
        baseline=np.sum((true-l0)*p,axis=1)
        comp=logdensity(dense,label)-z-r0+a
        cols=[baseline,comp]
        for deg in (1,2,3,4):
            k=deg*(deg+3)//2
            c=project(l0,p,P[:,:k])
            q=l0+c@P[:,:k].T
            l=normalize(q)
            left=np.sum((true-l)*p,axis=1)
            loss=np.sum(c*x[:,:k],axis=1)-logsumexp(q,axis=1)
            if np.min(baseline-left)<-1.e-8:raise ArithmeticError
            cols.extend([left,loss,np.linalg.norm(c,axis=1)])
        out.append(np.stack(cols,axis=1))
    return np.concatenate(out)
def run(m):
    d=load(path(m,0))['test']
    t=time.perf_counter()
    v=compare(d,m)
    c=compare(d,m,n=26,length=512)
    out=[]
    for k in range(4):
        i=2+k*3
        x=v[:,i];true=v[:,i+1]
        r=dict(m=m,order=k+1,n=len(v),kl=v[:,0].mean(),remain=x.mean(),
               fraction=1.-x.mean()/v[:,0].mean(),gain=true.mean(),teacher=v[:,1].mean(),
               advantage=(true-v[:,1]).mean(),se=(true-v[:,1]).std()/np.sqrt(len(v)),
               mag=np.median(v[:,i+2]),quad=abs(c[:,i]-v[:len(c),i]).mean())
        out.append(r)
        print(m,k+1,round(r['fraction'],5),round(r['gain'],6),round(r['teacher'],6),
              round(r['quad'],8),round(time.perf_counter()-t,2))
    save(f'gain_capacity_{m}',out)
if __name__=='__main__':run(int(sys.argv[1]))
