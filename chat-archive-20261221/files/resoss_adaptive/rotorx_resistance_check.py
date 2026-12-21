"""Independent Gaussian projection, stationary moment and finite-sample checks."""
from rotorx_resistance import *
from rotorx_pair import gaussian
import rotorx_graph as graph
def transfer(z,mode,m,h,rng):
    # Direct expectations conditioned on each sensor pair and each
    # coincident measurement time. No overlap or lag-bin formula.
    q=rng.uniform(.01,.32);p=rng.uniform(.01,.32);c=rng.uniform(-.88,.88)*np.sqrt(q*p)
    beta=rng.uniform(-2.,2.)
    probs=rng.dirichlet(np.ones(7))
    V=gaussian(rng,(7,2))+1.2
    if mode=='point':V[:]=1.
    U=np.column_stack([V[:,0],V[:,0].conj(),V[:,1],V[:,1].conj()])
    target=abs((probs@V[:,0])*(probs@V[:,1]))**2*np.exp(-q*m-p)*np.expm1(c)
    cross=gaussian(rng,(2*h+1,))*.3
    own=gaussian(rng,(2*h+1,))*.3
    other=gaussian(rng,(2*h+1,))*.3
    # The lag-dependent offsets may even be arbitrary complex numbers.
    val=[]
    t=np.arange(h)
    K=np.minimum.outer(t,t)
    for l,k,i,j in z['cells']:
        a=np.eye(h)[i+l]-np.eye(h)[i]
        b=np.eye(h)[j+k]-np.eye(h)[j]
        r=.5*(q*a@K@a+p*b@K@b-2.*c*a@K@b)
        sig=np.exp(1j*beta*t@(a-m*b)-r)
        idx=np.array([i+l,i,j,j+k])
        for step in np.unique(idx):
            sig*=probs@np.prod(U[:,idx==step],axis=1)
        nuisance=cross[h+i+l-j-k]*cross[h+i-j].conj()
        val.append((sig+nuisance+own[h+l]*other[h+k]).real)
    return z['w']@np.asarray(val),target
def algebra():
    rng=np.random.default_rng(2316800000)
    out=[]
    for m in (2,3,4):
        for mode in ('point','arbitrary','window'):
            z=network(m,H,mode)
            a,b=z['A'],z['f']
            # Direct minimum-norm solve on all individual time indices.
            v=np.linalg.lstsq(a,b,rcond=1.e-12)[0]
            err=abs(v-z['w']).max()
            # Collapse exact parallel edges and use a reduced incidence matrix.
            unique,index,count=np.unique(z['edges'],axis=0,return_inverse=True,return_counts=True)
            C=np.zeros((len(a),len(unique)))
            C[unique[:,0],np.arange(len(unique))]=1.
            C[unique[:,1],np.arange(len(unique))]=-1.
            f,p=potential(C,b,count)
            reduced=(f/count)[index.ravel()]
            err=max(err,abs(reduced-v).max())
            identity=max(abs(u-y)for u,y in(transfer(z,mode,m,H,rng)for _ in range(6)))
            x=gaussian(rng,(7,H,3));y=gaussian(rng,(7,H,4))
            direct=np.zeros(7)
            for w,(l,k,i,j)in zip(v,z['cells']):
                s=np.sum(x[:,i+l]*x[:,i].conj(),axis=1)
                t=np.sum(y[:,j+k]*y[:,j].conj(),axis=1)
                direct+=w*((s-(l==0)*.7)*(t.conj()-(k==0)*.9)).real
            actual=moments(x,y,m,mode,(.7,.9))
            scale=abs(actual-direct).max()
            if max(err,identity,scale)>1.e-9:raise ArithmeticError((m,mode,err,identity,scale))
            out.append(dict(m=m,mode=mode,incidence=err,signal=identity,individual=scale))
            print(m,mode,err,identity,scale,flush=True)
    write('resistance_check',out)
def numerical_span():
    """A deliberately small panel. Build constraints from a continuum of
    physical laws by direct sampling of their moment functions."""
    h=8;m=2
    rng=np.random.default_rng(2316800001)
    rows=[]
    for mode in ('point','arbitrary'):
        z=network(m,h,mode)
        cells,A,w=z['cells'],z['A'],z['w']
        l,k,i,j=cells.T
        d=j-i
        t=np.arange(h);K=np.minimum.outer(t,t)
        a=np.eye(h)[i+l]-np.eye(h)[i];b=np.eye(h)[j+k]-np.eye(h)[j]
        va=np.sum((a@K)*a,1);vb=np.sum((b@K)*b,1);mix=np.sum((a@K)*b,1)
        # Equality pattern evaluated from the actual four coordinates.
        idx=np.column_stack([i+l,i,j,j+k])
        masks=sum((idx==idx[:,[j0]])*(1<<j0)for j0 in range(4))
        masks=np.sort(masks,axis=1)
        masks=np.where(masks==np.column_stack([np.zeros(len(idx),int),masks[:,:-1]]),0,masks)
        def basis(n):
            atoms=gaussian(rng,(n,6,2))+.7*gaussian(rng,(n,1,2))
            if mode=='point':atoms[:]=1.
            U=np.stack([atoms[:,:,0],atoms[:,:,0].conj(),atoms[:,:,1],atoms[:,:,1].conj()],axis=2)
            table=np.ones((n,16),complex)
            for v in range(1,16):
                z0=np.array([bool(v&(1<<k0))for k0 in range(4)])
                table[:,v]=np.mean(np.prod(U[:,:,z0],axis=2),axis=1)
            gain=np.prod(table[:,masks],axis=2)
            beta=rng.uniform(-np.pi,np.pi,(n,1))
            q=rng.uniform(.0,2.,(n,1));p=rng.uniform(.0,2.,(n,1))
            c=rng.uniform(-.95,.95,(n,1))*np.sqrt(p*q)
            f=np.exp(1j*beta*(l-m*k)-.5*q*va-.5*p*vb+c*mix)
            receiver=gaussian(rng,(n,2*h+1))
            B=receiver[:,h+i+l-j-k]*receiver[:,h+i-j].conj()
            return np.concatenate([(gain*f).real,B.real],axis=0)
        C=basis(1536)
        sv=np.linalg.svd(C,compute_uv=False)
        expected=np.linalg.matrix_rank(A,tol=1.e-9)
        empirical=int(np.sum(sv>1.e-8))
        v=np.linalg.lstsq(C,C@w,rcond=1.e-12)[0]
        err=abs(v-w).max()
        rows.append(dict(m=m,H=h,mode=mode,rank=expected,numerical=empirical,
              singular=sv[expected-1],next_value=sv[expected],error=err))
        if err>1.e-7 or empirical!=expected:raise ArithmeticError(rows[-1])
    write('resistance_span',rows)
def null_checks(n=32768):
    rows=[]
    rng=np.random.default_rng(2316800002)
    for m in (2,3,4):
        for p,r in ((1,1),(4,3)):
            vx=.7/p;vy=1.1/r
            seq=[]
            for sl in parts(n,256):
                x=gaussian(rng,(sl.stop-sl.start,H,p))*np.sqrt(vx)
                y=gaussian(rng,(sl.stop-sl.start,H,r))*np.sqrt(vy)
                u={mode:moments(x,y,m,mode,(p*vx,r*vy))for mode in ('point','arbitrary','window')}
                u['zero_center']=moments(x,y,m)
                u['old']=graph.evaluate(x,y,m)['full_balanced']
                seq.append(u)
            for k,a in mixed(seq).items():
                expected=variance(m,H,p,r,vx,vy,'arbitrary'if k in ('old','zero_center')else k)
                actual=np.mean(a*a)
                se=np.std(a*a,ddof=1)/np.sqrt(n)
                rows.append(dict(m=m,p=p,r=r,vx=vx,vy=vy,n=n,key=k,average=a.mean(),se0=a.std(ddof=1)/np.sqrt(n),
                    lower=expected,second=actual,ratio=actual/expected,se=se,z=(actual-expected)/se))
        print('null',m,max(abs(v['z'])for v in rows if v['m']==m and v['key']not in ('old','zero_center')),flush=True)
    write('resistance_null',rows)
    if max(abs(v['z'])for v in rows if v['key']not in ('old','zero_center'))>5.:raise ArithmeticError('white law')
if __name__=='__main__':algebra();numerical_span();null_checks()
