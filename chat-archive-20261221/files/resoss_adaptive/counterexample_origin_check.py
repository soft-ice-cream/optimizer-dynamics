"""Independent dense initial-state and full Hessian checks. One CPU thread."""
from common import np,save
from period_core import S,draws
from period_bounded import derivatives
import origin as fast
import origin_minimum as tangent
import origin_project as project
import period_bounded as bounded

def cart(x):
    return np.stack([x.real,x.imag],axis=-1).reshape(-1)
def cpl(y):
    return y[...,::2]+1j*y[...,1::2]

def frozen(d,m,tau,x,shared,scale=1.):
    """Compute the free intercept and flux solely from dense frozen matrices."""
    K=d[7].shape[1]
    eps=tau/K
    sigma=np.repeat(d[6][0],2)
    a=1j*x*d[5][0]
    A=np.zeros((4,2-int(shared)))
    for i in range(2):A[2*i:2*i+2,0 if shared else i]=cart(a[i])
    D=np.repeat(d[2][0]*d[3][0],2)
    C=np.diag(D)+A@A.T
    H=np.tri(K)
    Q=np.kron(np.eye(K),np.diag(sigma**2))+eps*np.kron(H@H.T,C)
    P=np.tile(np.eye(4),(K,1))
    j=np.arange(S)[:,None]*np.array([1,m])[None]
    wave=np.exp(2j*np.pi*j/S)
    pos=np.sqrt(2.)*(wave*x[None]).real
    F=np.column_stack([m*pos[:,0]**(m-1)*pos[:,1],pos[:,0]**m])
    R=cart((1j*np.conj(wave)*F/np.sqrt(2.)).mean(0))
    p=np.kron((np.arange(K)+.5)*eps,R)
    M=P.T@np.linalg.solve(Q,P)
    u=np.linalg.solve(M,P.T@np.linalg.solve(Q,p))
    y=u.copy()
    edge=[]
    for i in range(2):
        e=np.zeros(4)
        e[2*i:2*i+2]=cart(x[i]/abs(x[i]))
        c=np.sqrt(e@M@e)/scale
        a=(abs(x[i])-np.sqrt(.45))*c
        b=(np.sqrt(1.85)-abs(x[i]))*c
        miss=(np.exp(-a)+np.exp(-b))/(1.+np.exp(-a-b))
        y-=e*(e@u)*miss
        edge.append(c)
    rho=np.linalg.solve(Q,p-P@y)
    g=H.T@rho.reshape(K,4)
    r=np.linalg.solve(Q,p-P@u)
    gt=H.T@r.reshape(K,4)
    return cpl(y),cpl(g),cpl(R),np.max(abs(gt[0])),np.array(edge)

def get_normals(d,shared):
    return np.concatenate([d[7].ravel(),d[8][:,:,:2-int(shared),:].ravel(),d[9].ravel()])

def null_response(d,m,tau,t,v,div):
    """Materialize every thermal column and the initial shift in the null flow."""
    K=d[7].shape[1]
    h=tau/(K*S)
    a=np.exp(-2*d[3][0]*h)
    b=np.sqrt(d[2][0]*(1.-a*a))
    w=2*np.pi*np.array([1,m])/S
    N=2*K*S
    q=np.zeros((2,N+1))
    p=q.copy()
    q[:,-1]=np.sqrt(2.)*v.real
    p[:,-1]=-np.sqrt(2.)*v.imag
    early=np.empty((K,2,S,N+1))
    Y=np.zeros((K,2,2,N+1))
    for k in range(K):
        for j in range(S):
            if j%2==0:
                c=2*np.sqrt(2.)/S*np.stack([np.cos(j*w),-np.sin(j*w)],axis=1)
                Y[k]+=c[:,:,None]*q[:,None,:]
            early[k,:,j]=q
            pm=a[:,None]*p
            pm[np.arange(2),2*S*k+np.arange(2)*S+j]+=b
            z=w+h*d[4][0]+np.sqrt(h)*d[5][0]*d[8][0,k,:,j]
            c=np.cos(z)[:,None];s=np.sin(z)[:,None]
            q,p=c*q+s*pm,-s*q+c*pm
    Y=Y.reshape(4*K,N+1)
    J=np.column_stack([Y[:,:-1],np.diag(np.tile(np.repeat(d[6][0],2),K))])
    r=np.linalg.solve(J@J.T,-Y[:,-1])
    field=J.T@r
    dq=early@np.r_[field[:N],1.]
    pos=bounded.simulate(d,m,t,tau)[1][0]
    for k in range(K):
        for j in range(S):
            r,s,u=derivatives(*pos[k,:,j],m)[2:5]
            step=.5*h if k==0 and j==0 else h
            fdot=np.array([[r,s],[s,u]])@dq[k,:,j]
            field[2*S*k+np.arange(2)*S+j]+=t*step*a/b*fdot
    return np.r_[d[7].ravel(),d[9].ravel()]@field-div

def dense(d,m,tau,t,v,shared):
    """Y and its first two derivatives by materializing the full Hessian.

    The last differential coordinate is a unit parameter change and initial
    displacement -v. Its mixed derivatives with every innovation are retained.
    Sensor coordinates are appended analytically outside the state recursion.
    """
    K=d[7].shape[1]
    h=tau/(K*S)
    T=d[2][0];gamma=d[3][0];det=d[4][0];nu=d[5][0];sigma=d[6][0]
    nclock=2-int(shared)
    D=(2+nclock)*K*S
    n=D+1
    ide=np.arange(2)
    x=np.stack([d[0][0],d[1][0]],axis=1)
    G=np.zeros((2,2,n));G[:,0,-1]=-np.sqrt(2.)*v.real;G[:,1,-1]=np.sqrt(2.)*v.imag
    H=np.zeros((2,2,n,n))
    y=d[9][0]*sigma[None,:,None]
    J=np.zeros((K,2,2,n))
    YH=np.zeros((K,2,2,n,n))
    a=np.exp(-2.*gamma*h)
    b=np.sqrt(T*(1.-a*a))
    w=2*np.pi*np.array([1,m])/S
    ka=np.sqrt(h)*nu
    for k in range(K):
        for j in range(S):
            if j%2==0:
                coeff=2*np.sqrt(2.)/S*np.stack([np.cos(j*w),-np.sin(j*w)],axis=1)
                y[k]+=coeff*x[:,0,None]
                J[k]+=coeff[:,:,None]*G[:,0,None,:]
                YH[k]+=coeff[:,:,None,None]*H[:,0,None,:,:]
            # Evaluating the same local potential derivatives permits a
            # separate test of the reverse contraction and source indexing.
            f,g,r,s,u,o,p,z,l=derivatives(*x[:,0],m)
            first=np.array([f,g])
            second=np.array([[r,s],[s,u]])
            third=np.array([[[o,p],[p,z]],[[p,z],[z,l]]])
            jac=second@G[:,0]
            hess=(second@H[:,0].reshape(2,-1)).reshape(2,n,n)
            hess+=np.einsum('aij,ik,jl->akl',third,G[:,0],G[:,0],optimize=True)
            step=.5*h if k==0 and j==0 else h
            x[:,1]=a*(x[:,1]-t*step*first)+b*d[7][0,k,:,j]
            G[:,1]=a[:,None]*(G[:,1]-t*step*jac)
            G[:,1,-1]-=a*step*first
            th=2*S*k+ide*S+j
            G[ide,1,th]+=b
            H[:,1]=a[:,None,None]*(H[:,1]-t*step*hess)
            H[:,1,-1,:]-=a[:,None]*step*jac
            H[:,1,:,-1]-=a[:,None]*step*jac
            aa=w+det*h+ka*d[8][0,k,:,j]
            clock=2*K*S+nclock*S*k+(ide if not shared else ide*0)*S+j
            for i in range(2):
                c=np.cos(aa[i]);s=np.sin(aa[i])
                B=np.array([[c,s],[-s,c]])
                x[i]=B@x[i];G[i]=B@G[i]
                H[i]=(B@H[i].reshape(2,-1)).reshape(2,n,n)
                R=ka[i]*np.array([[0.,1.],[-1.,0.]])
                vary=R@G[i]
                idx=clock[i]
                H[i,:,idx,:]+=vary
                H[i,:,:,idx]+=vary
                H[i,:,idx,idx]-=ka[i]**2*x[i]
                G[i,:,idx]+=R@x[i]
    return y.ravel(),J.reshape(4*K,n),YH.reshape(4*K,n,n)

def one(m,K,shared,case):
    seed=1863000000+100000*m+1000*K+10*case+int(shared)
    tau=[.72,.002/K,.12][case]
    t=[.65,-.71,.28][case]
    scale=[1.,2.,.65][case]
    d=draws(1,K,m,seed,clock='shared' if shared else 'independent')
    x=(d[0][0]-1j*d[1][0])/np.sqrt(2.)
    if case==2:
        x=x/abs(x)*np.sqrt(np.array([.45,1.85]))
        d[0][0]=np.sqrt(2.)*x.real;d[1][0]=-np.sqrt(2.)*x.imag
    v,g,R,bc,edge=frozen(d,m,tau,x,shared,scale)
    fv=fast.fields(d,m,tau,'free',scale)
    div=0.
    # Five-point stencil, extended analytically just across a boundary.
    hh=1.e-5
    for i in range(4):
        def evaluate(dx):
            y=x.copy();y[i//2]+=dx*(1j if i%2 else 1.)
            vv=frozen(d,m,tau,y,shared,scale)[0]
            return cart(vv)[i]
        div+=(-evaluate(2*hh)+8*evaluate(hh)-8*evaluate(-hh)+evaluate(-2*hh))/(12*hh)
    edge_error=max(abs((x.conj()*v).real)) if case==2 else 0.
    y,YJ,YH=dense(d,m,tau,t,v,shared)
    z=get_normals(d,shared)
    sigma=np.tile(np.repeat(d[6][0],2),K)
    A=YJ[:,:-1]
    J=np.column_stack([A,np.diag(sigma)])
    p=YJ[:,-1]
    D=A.shape[1]
    Q=J@J.T
    r=np.linalg.solve(Q,p)
    w=J.T@r
    H=YH[:,:-1,:-1]
    dQ=(H.reshape(-1,D)@A.T).reshape(4*K,D,4*K)
    dQ+=dQ.transpose(2,1,0).copy()
    dp=YH[:,:-1,-1]
    dr=np.linalg.solve(Q,dp-(dQ@r))
    divergence=np.trace(H,axis1=1,axis2=2)@r+(A*dr).sum()
    original=fast.labels(d,m,t,tau,'free',scale)[1][0]
    minimum=tangent.labels(d,m,t,tau,'free',scale)[1][0]
    bridge=project.shifted(d,m,np.array([t]),tau,fv)[0]
    bridge_ref=null_response(d,m,tau,t,v,div)
    all_ref=z@w-divergence-div
    h=tau/(K*S)
    phase=2*np.pi*np.array([1,m])[:,None]*np.arange(S)[None,:]/S
    b=np.sqrt(2*h*d[2][0]*d[3][0])[None,:,None]*(g.conj()[...,None]*(-1j)*np.exp(-1j*phase)).real
    c=np.sqrt(h)*d[5][0][None,:]*(x.conj()[None,:]*g).imag
    if shared:c=c.sum(1,keepdims=True)
    c=np.repeat(c[...,None],S,axis=2)
    dyn=np.concatenate([b.ravel(),c.ravel()])
    open_ref=-div+z[:D]@dyn+z[D:]@((p-A@dyn)/sigma)
    yref=fast.labels(d,m,t,tau,'free',scale)[0][0]
    err=dict(R=max(abs(R-fv['R'][0])),g=abs(g-fv['g'][0]).max(),v=max(abs(v-fv['v'][0])),
             div=abs(div-fv['div'][0]),flux=edge_error,dirichlet=bc,obs=max(abs(y-cart(yref))),
             open=abs(open_ref-original),minimum=abs(all_ref-minimum),
             hessian=abs(H-H.swapaxes(-1,-2)).max(),bridge=abs(bridge-bridge_ref),
             open_nodiv=abs(open_ref+div-(original+fv['div'][0])),
             minimum_nodiv=abs(all_ref+div-(minimum+fv['div'][0])),
             bridge_nodiv=abs(bridge_ref+div-(bridge+fv['div'][0])))
    assert max(err.values())<5.e-7,(m,K,shared,case,err)
    return dict(m=m,K=K,shared=int(shared),case=case,seed=seed,tau=tau,t=t,**err)

if __name__=='__main__':
    rows=[]
    for K in [2,3]:
        for m in [1,2,3]:
            for share in [True,False]:
                for case in [0,1,2]:
                    rows.append(one(m,K,share,case))
            print(K,m,{k:max(r[k]for r in rows)for k in list(rows[0])[7:]},flush=True)
    save('counterexample_origin_check',rows)
