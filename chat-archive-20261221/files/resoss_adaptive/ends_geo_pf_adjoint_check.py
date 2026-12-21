"""Independent Gaussian density, inversion and physical replay checks."""
from common import np,save
from period_core import draws,S,quadrature
from period_bounded import simulate
from posterior_gate import AMP
import ends_geo_pf_adjoint as adj

def dense(seed,method):
    rng=np.random.default_rng(seed)
    A=rng.normal(size=(8,4*S))*.4
    d=rng.normal(size=8)
    z=rng.normal(size=4*S)
    v=rng.normal(size=8);u=np.empty_like(z)
    C=np.eye(8)+A@A.T
    L=np.linalg.cholesky(C)
    P=np.eye(4*S)+A.T@A
    m=A.T@np.linalg.solve(C,d)
    if method=='triangular':args=(A,m,z,u);fn=adj._triangular
    elif method=='symmetric':args=(A,m,z,u);fn=adj._symmetric
    else:args=(A,d,L,z,u,v);fn=adj._auxiliary
    old=z.copy()
    a=fn(*args,True)
    b=fn(*args,False)
    expected=.5*((z-m)@P@(z-m)-z@z-np.linalg.slogdet(P)[1])
    err=max(abs(a-expected),abs(b-expected),np.max(abs(z-old)))
    if method=='triangular':err=max(err,np.max(abs(np.linalg.cholesky(P).T@(z-m)-u)))
    if method=='symmetric':
        ev,U=np.linalg.eigh(P)
        err=max(err,np.max(abs(U@(np.sqrt(ev)*(U.T@(z-m)))-u)))
    assert err<1.e-8,(method,err)
    return dict(seed=seed,method=method,error=err)

def physical(m,K,c,seed,method,clock):
    d=draws(3,K,m,seed,c/K,clock)
    rng=np.random.default_rng(seed+1)
    y,M,truth,_=adj.anchor(d,m,c/K,rng,'prior')
    state=adj.chart.prepare(y,m,c/K)
    opt=dict(sweeps=2,method=method,iterations=2,replay=True)
    b=adj.particles(state,rng,truth=truth,count=2,pool=4,**opt)
    i=np.arange(0,len(b['s']),2);t=(truth['s']>0.).astype(int)
    s=b['s'];X=b['X'];C=b['C'];x=b['x']
    v=dict(slots=s[i,t],x=x[i,t],s=-truth['s'],xi=X[i,:,t],clk=C[i,:,t],aux=b['aux'][i])
    a=adj.particles(state,rng,truth=v,**opt)
    inv=max(np.max(abs(a['X']-X[i])),np.max(abs(a['C']-C[i])),np.max(abs(a['x']-x[i])))
    sym=np.max(abs(a['raw']-b['raw']))
    # Score both endpoint trajectories via independent Gaussian identities.
    p=state['p'];owner=b['owner'];n=len(owner);eps=state['eps'];coef=quadrature(m)
    g=adj.flow._backends(np.repeat(owner,2),s.reshape(-1,9),p['obs'],p['r'],
                         *state['G'],eps,np.tile([1.,-1.],n))
    mu,V,xi0,clk0=adj._guides(owner,s,p['obs'],p['r'],p['phase'],m,eps,coef,g[3],2,0.,1.)
    vals=np.empty((n,2))
    for t in range(2):
        side=1.-2.*t
        h=s[:,t].copy();xx=x[:,t].copy();xi=X[:,:,t].copy();clk=C[:,:,t].copy()
        data=adj.dual.package(xx,h,xi,clk,m)
        pred=simulate(data,m,np.full(n,AMP*side),c/K)[0]
        obs_error=np.sum(abs((y[owner]-pred)/h[:,None,7:])**2,axis=(1,2))
        row=np.arange(n)*2+t
        x0,wt=adj.flow.initial(p['phase'][owner,0],mu[row,0],V[row,0],None,xx)
        for a in range(n):
            j=row[a];o=owner[a];state0=x0[a].copy()
            q=np.linalg.solve(V[j,0],state0-mu[j,0])
            val=wt[a]+np.log(state0[::2]).sum()+np.linalg.slogdet(V[j,0])[1]+.5*q@q
            val-=.5*obs_error[a]+np.log(g[2][j]).sum()
            for k in range(K):
                last=k+1==K;kk=k if last else k+1;size=4 if last else 8
                args=(m,eps,p['phase'][o,k],p['phase'][o,kk],p['r'][o,k],side,k==0,coef)
                Y=np.empty(8);J=np.empty((8,5));B=np.empty((8,2,2,S))
                U=xi0[j,k].copy();W=clk0[j,k].copy()
                for it in range(2):
                    adj.lap._block(state0,h[a],*args,U,W,0.,1.,0.,Y,J,B)
                    R=np.zeros((8,8));R[:4,:4]=np.diag(g[2][j,k]**2)
                    R[4:,4:]=V[j,kk]@V[j,kk].T
                    H=B[:size].reshape(size,-1)
                    R=R[:size,:size]
                    d=(np.r_[p['obs'][o,k],mu[j,kk]]-Y)[:size]+H@np.r_[U.ravel(),W.ravel()]
                    G=R+H@H.T
                    center=(H.T@np.linalg.solve(G,d)).reshape(2,2,S)
                    U=center[0];W=center[1]
                    if h[a,6]>.5:W[1]=W[0]
                z=np.r_[xi[a,k].ravel(),clk[a,k].ravel()]
                e=d-H@z
                val+=.5*(np.linalg.slogdet(R)[1]-np.linalg.slogdet(G)[1]
                        -d@np.linalg.solve(G,d)+e@np.linalg.solve(R,e))
                out=np.empty(8)
                adj._exact(state0,h[a],xi[a,k],clk[a,k],*args,out[:4],out[4:])
                state0=out[4:]
            vals[a,t]=val
    err=np.max(abs(vals-b['physical']))
    assert max(inv,sym,err)<1.e-7,(m,K,c,seed,method,inv,sym,err)
    return dict(m=m,K=K,c=c,seed=seed,clock=clock,method=method,inverse=inv,symmetry=sym,density=err)

def check():
    rows=[];gauss=[]
    for j,method in enumerate(('triangular','symmetric','auxiliary')):
        for k in range(12):gauss.append(dense(3008640000+j*100+k,method))
        for l,(K,c)in enumerate(((12,.03),(12,1.),(12,8.64),(48,1.))):
            for m in (1,2,3):
                seed=3008641000+1000*j+100*l+10*m
                rows.append(physical(m,K,c,seed,method,'shared'if (j+l+m)%2 else 'independent'))
    save('ends_geo_pf_adjoint_dense',gauss)
    save('ends_geo_pf_adjoint_check',rows)
    print(max(x['error']for x in gauss),
          {k:max(x[k]for x in rows)for k in ('inverse','symmetry','density')})

if __name__=='__main__':check()
