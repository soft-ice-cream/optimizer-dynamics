"""Dense Gaussian and finite-difference checks on smoothed transport."""
from common import np,save
from period_core import draws,quadrature,S
from posterior_gate import AMP
from period_bounded import simulate
from scipy.special import logsumexp
import ends_geo_pf_smooth as sm
from ends_geo_pf import chart,dual,tangent,flow,_exact

def message(seed,last):
    rng=np.random.default_rng(seed)
    J=rng.normal(size=(8,12))
    x=rng.normal(size=4);z=rng.normal(size=8);Y=rng.normal(size=8)
    obs=rng.normal(size=4);nmu=rng.normal(size=4)
    scale=rng.uniform(.05,.25,size=4)
    U=rng.normal(size=(4,4));nV=np.linalg.cholesky(.4*np.eye(4)+U@U.T)
    mu=np.zeros(4);V=np.zeros((4,4));P=np.zeros((8,8));st=np.zeros(8);reg=np.zeros((8,4))
    ridge=1.e-6
    sm._message(Y,J,x,z,scale,obs,nmu,nV,last,mu,V,st,reg,P,ridge)
    N=np.zeros((8,8));N[:4,:4]=np.diag(scale**2);N[4:,4:]=nV@nV.T
    count=4 if last else 8
    H=J[:count];G=np.linalg.inv(N[:count,:count])
    y=(np.r_[obs,nmu]-Y+J@np.r_[x,z])[:count]
    precision=H.T@G@H+np.diag(np.r_[np.full(4,ridge),np.ones(8)])
    # An arbitrary near-singular observation Jacobian can make the
    # dense 12x12 precision ill-conditioned. Use 55 decimal digits
    # in this independent test, and retain the original double check.
    import mpmath as mp
    cov64=np.linalg.inv(precision)
    with mp.workdps(55):
        mat=lambda q:mp.matrix(np.asarray(q).tolist())
        U=mat(H);Gm=mat(N[:count,:count])**-1
        A=U.T*Gm*U+mp.diag(np.r_[np.full(4,ridge),np.ones(8)].tolist())
        W=A**-1
        a=U.T*Gm*mat(y)+mat(np.r_[x*ridge,np.zeros(8)])
        center=W*a
        beta=W[4:,:4]*(W[:4,:4]**-1)
        cond=W[4:,4:]-beta*W[:4,4:]
        unpack=lambda q:np.asarray(q.tolist(),float)
        cov=unpack(W)
        expected=[unpack(center[:4,:]).ravel(),cov[:4,:4],unpack(cond),
                  -unpack(beta),unpack(center[4:,:]-beta*center[:4,:]).ravel()]
    actual=[mu,V@V.T,np.linalg.inv(P@P.T),reg,st]
    absolute=[np.max(abs(u-v))for u,v in zip(actual,expected)]
    relative=[e/max(1.,np.max(abs(v)))for e,v in zip(absolute,expected)]
    err=max(relative)
    if err>1.e-7:raise ArithmeticError((seed,last,err))
    return dict(error=err,absolute=max(absolute),condition=np.linalg.cond(precision),
                dense64=np.max(abs(cov64[:4,:4]-actual[1])))

def density(state,b,sweeps,local):
    m=state['m'];p=state['p'];eps=state['eps'];coef=quadrature(m)
    h=b['s'];owner=b['owner'];n=len(h);K=p['obs'].shape[1]
    g=flow._backends(np.repeat(owner,2),h.reshape(-1,9),p['obs'],p['r'],
                     *state['G'],eps,np.tile([1.,-1.],n))
    val=np.empty((n,2))
    deriv=0.
    for t in range(2):
        s=1.-2.*t
        X=b['X'][:,:,t].copy();C=b['C'][:,:,t].copy()
        x=b['x'][:,t].copy()
        d=dual.package(x,h[:,t].copy(),X,C,m)
        y=simulate(d,m,np.full(n,s*AMP),K*eps)[0]
        error=.5*np.sum(abs((state['y'][owner]-y)/h[:,t,None,7:])**2,axis=(1,2))
        z,ex,ec,R=sm._project(owner,h.mean(1),state['G'][0],state['U'],X,C)
        mu,V,st,reg,P=sm._pilot(owner,h,m,eps,p['obs'],p['phase'],p['r'],coef,ex,ec,R,
                                g[2],g[3],sweeps,1.e-7)
        row=2*np.arange(n)+t
        init,wt=flow.initial(p['phase'][owner,0],mu[row,0],V[row,0],None,x)
        for a in range(n):
            j=row[a];i=owner[a]
            xx=init[a];U=V[j,0]
            w=np.linalg.solve(U,xx-mu[j,0])
            v=wt[a]+np.log(xx[::2]).sum()+np.linalg.slogdet(U)[1]+.5*(w@w)-error[a]
            v-=np.log(g[2][j]).sum()
            for k in range(K):
                last=k+1==K;kk=k if last else k+1
                args=(m,eps,p['phase'][i,k],p['phase'][i,kk],p['r'][i,k],s,k==0,coef)
                center=st[j,k]-reg[j,k]@xx
                H=h[a,t]
                if local:
                    A=np.empty((2,S));B=np.empty_like(A)
                    tangent._assemble(R[a,k],ex[a,k],ec[a,k],center,A,B)
                    F=np.empty(8);J=np.empty((8,12));M=np.zeros((2,2,S,12));M[:,:,:,4:]=R[a,k]
                    sm._linear(xx,H,A,B,*args,M,F,J)
                    if a==0 and k==0:
                        ref=np.empty_like(J[:,:4])
                        for l in range(4):
                            out=np.empty((2,8))
                            for q in range(2):
                                dx=np.eye(4)[l]*(1.-2.*q)*1.e-5
                                _exact(xx+dx,H,A,B,*args,out[q,:4],out[q,4:])
                            ref[:,l]=(out[0]-out[1])/(2.e-5)
                        deriv=max(deriv,np.max(abs(J[:,:4]-ref)))
                    response=J[:,4:]
                    cov=np.zeros((8,8));cov[:4,:4]=np.diag(g[2][j,k]**2)
                    cov[4:,4:]=V[j,kk]@V[j,kk].T
                    y0=np.r_[p['obs'][i,k],mu[j,kk]]-F+response@center
                    if last:cov=cov[:4,:4];response=response[:4];y0=y0[:4]
                    Q=response.T@np.linalg.inv(cov)
                    precision=np.eye(8)+Q@response
                    center=np.linalg.solve(precision,Q@y0)
                else:precision=P[j,k]@P[j,k].T
                u=z[a,k]-center
                v+=.5*(u@precision@u-z[a,k]@z[a,k]-np.linalg.slogdet(precision)[1])
                out=np.empty(8)
                _exact(xx,H,X[a,k],C[a,k],*args,out[:4],out[4:])
                xx=out[4:]
            val[a,t]=v
    zz=dual._both_evidence(owner,h[:,0].copy(),p['obs'],p['r'],*state['G'],eps)
    val[:,1]+=b['jac']
    w=b['Z']+logsumexp(val,axis=1)-logsumexp(zz,axis=1)
    r=np.tanh(.5*(val[:,0]-val[:,1]))
    return np.max(abs(w-b['logw'].ravel())),np.max(abs(r-b['signs'].ravel())),deriv

def trial(m,K,c,clock,seed,sweeps,local):
    rng=np.random.default_rng(seed+1)
    data=draws(3,K,m,seed,c/K,clock)
    y,M,truth,old=sm.anchor(data,m,c/K,rng,'prior')
    state=chart.prepare(y,m,c/K)
    opts=dict(sweeps=sweeps,local=local,replay=True)
    b=sm.particles(state,rng,truth=truth,count=2,pool=4,**opts)
    s=b['s'];X=b['X'];C=b['C'];x=b['x']
    i=np.arange(0,len(s),2);t=(truth['s']>0.).astype(int)
    other=dict(slots=s[i,t],x=x[i,t],s=-truth['s'],xi=X[i,:,t],clk=C[i,:,t])
    a=sm.particles(state,rng,truth=other,count=1,**opts)
    err=max(np.max(abs(a['X']-X[i])),np.max(abs(a['C']-C[i])),np.max(abs(a['x']-x[i])))
    sym=np.max(abs(a['raw']-b['raw']))
    w,z,dx=density(state,b,sweeps,local)
    assert max(err,sym,w,z,dx)<1.e-7,(m,K,c,seed,err,sym,w,z,dx)
    return dict(m=m,K=K,c=c,clock=clock,seed=seed,sweeps=sweeps,local=int(local),
                inverse=err,symmetry=sym,density=w,posterior=z,derivative=dx)

def check():
    vals=[]
    for i in range(128):
        e=message(3008540000+i,i%2==0)
        vals.append(dict(seed=3008540000+i,last=int(i%2==0),**e))
    save('ends_geo_pf_smooth_gaussian',vals)
    rows=[]
    for j,(K,c) in enumerate(((12,.03),(12,1.),(12,8.64),(48,1.))):
        for m in (1,2,3):
            for t,clock in enumerate(('independent','shared')):
                for l,(sweeps,local)in enumerate(((1,False),(2,True),(4,True))):
                    seed=3008541000+1000*j+100*m+10*t+2*l
                    rows.append(trial(m,K,c,clock,seed,sweeps,local))
    save('ends_geo_pf_smooth_check',rows)
    print(max(x['error']for x in vals),{k:max(x[k]for x in rows)for k in
          ('inverse','symmetry','density','posterior','derivative')})

if __name__=='__main__':check()
