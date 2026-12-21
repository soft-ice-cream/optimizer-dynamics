"""Strong controls. The microstep system identifier assumes a homogeneous update
linear in state and squared parameters; neither its matrices nor noise scale
are supplied. The antithetic control spends two simulations at each input.
"""
from common import *
from markov_response import training,S,design,transition,driver,covariance,solve,coefficients,fit,evalfit
from markov_periodic import simulate
from period_core import njit
from math import sqrt

def pair(data,order=3,hidden=False):
    t,x,y,z=(v[:len(v)//2]for v in data)
    y2=simulate(t,x,-z[:,None])[:,-1]
    mean=.5*(y+y2);e=.5*(y-y2)
    X=design(t,x,order,'orbit')
    b=dict(coef=solve(X,mean-x),mode='orbit',order=order,noise='shape',motion=-1,base=np.zeros((2,2)))
    F=transition(t,b)
    if hidden:
        q=driver(F,z,-1)
        scale=(e*q).sum()/(q*q).sum()
    else:
        Q=covariance(F)
        scale=np.sqrt((e*np.linalg.solve(Q,e[:,:,None])[:,:,0]).mean())
    b.update(scale=scale,err=np.array([np.mean((mean-(F@x[:,:,None])[:,:,0])**2)**.5]))
    return b

@njit
def linearize(U,x,y,z,v,hidden):
    n=len(x)
    out=np.empty((n,2,9))
    deriv=np.empty((9,2))
    for i in range(n):
        M=np.empty((2,2))
        for j in range(4):
            M[j//2,j%2]=U[i,0]*v[j]+U[i,1]*v[4+j]+(1. if j%3==0 else 0.)
        deriv[:]=0.
        a=x[i,0];b=x[i,1]
        for s in range(S):
            for k in range(9):
                u=deriv[k,0];w=deriv[k,1]
                deriv[k,0]=M[0,0]*u+M[0,1]*w
                deriv[k,1]=M[1,0]*u+M[1,1]*w
            for j in range(2):
                r=U[i,j]*a;t=U[i,j]*b
                deriv[j*4,0]+=r;deriv[j*4+1,0]+=t
                deriv[j*4+2,1]+=r;deriv[j*4+3,1]+=t
            a,b=M[0,0]*a+M[0,1]*b,M[1,0]*a+M[1,1]*b
            if hidden:
                deriv[8,0]+=z[i,s,0]/sqrt(S);deriv[8,1]+=z[i,s,1]/sqrt(S)
                a+=v[8]*z[i,s,0]/sqrt(S);b+=v[8]*z[i,s,1]/sqrt(S)
        for k in range(9):
            out[i,0,k]=deriv[k,0];out[i,1,k]=deriv[k,1]
        y[i,0]=a;y[i,1]=b
    return out

@njit
def transfer(t,coef):
    F=np.empty((len(t),2,2));Q=np.empty_like(F)
    for i in range(len(t)):
        u=t[i,0]*t[i,0];v=t[i,1]*t[i,1]
        a=1.+coef[0]*u+coef[4]*v;b=coef[1]*u+coef[5]*v
        c=coef[2]*u+coef[6]*v;d=1.+coef[3]*u+coef[7]*v
        p=s=1.;q=r=A=B=C=0.
        for j in range(S):
            A+=p*p+q*q;B+=p*r+q*s;C+=r*r+s*s
            p,q,r,s=a*p+b*r,a*q+b*s,c*p+d*r,c*q+d*s
        F[i,0,0]=p;F[i,0,1]=q;F[i,1,0]=r;F[i,1,1]=s
        Q[i,0,0]=A/S;Q[i,0,1]=B/S;Q[i,1,0]=B/S;Q[i,1,1]=C/S
    return F,Q

def identify(data,hidden,iterations=7):
    t,x,y,z=data
    h=y-x
    U=t*t
    f=(U[:,:,None]*x[:,None,:]).reshape(len(t),4)
    if not hidden:z=np.zeros((len(x),S,2))
    v=np.zeros(9)
    v[:8]=np.linalg.lstsq(f,h,rcond=None)[0].reshape(2,2,2).transpose(0,2,1).ravel()/S
    v[8]=np.sqrt(np.mean((h-f@(v[:8].reshape(2,2,2).transpose(0,2,1).reshape(4,2)*S))**2))
    pred=np.empty_like(x)
    errors=[]
    for it in range(iterations):
        X=linearize(U,x,pred,z,v,hidden)
        delta=y-pred
        errors.append(np.sqrt(np.mean(delta**2)))
        if hidden:
            step=solve(X,delta)
            v+=step
        else:
            # Weighted least squares for a measured conditional mean.
            R=transfer(t,v)[1]
            W=np.linalg.cholesky(R)
            step=solve(np.linalg.solve(W,X[:,:,:8]),np.linalg.solve(W,delta[:,:,None]))
            v[:8]+=step
        if np.max(abs(step))<1.e-14:break
    if not hidden:
        F,Q=transfer(t,v)
        delta=y-(F@x[:,:,None])[:,:,0]
        v[8]=np.sqrt((delta*np.linalg.solve(Q,delta[:,:,None])[:,:,0]).mean())
    if not np.isfinite(v).all() or v[8]<=0.:raise ArithmeticError('Identifier')
    return dict(mode='identifier',coef=v,err=np.array(errors),scale=v[8])
def evaluate(t,b):
    if b['mode']=='identifier':
        F,Q=transfer(t,b['coef'])
        return F,Q*b['scale']**2
    if b['mode']=='lift':return lifted(t,b)
    if b['mode']=='mlp':
        from markov_neural import predict
        return predict(t,b)
    return evalfit(t,b)

def timebasis(rank):
    grid=np.linspace(-1.,1.,S)
    P=np.polynomial.legendre.legvander(grid,rank-1)
    return np.linalg.qr(P)[0]
def lifted_fit(data,degree=3,rank=2,mode='plain'):
    from markov_response import basis
    t,x,y,z=data
    H=(timebasis(rank).T@z).reshape(len(t),2*rank)
    P=basis(t,degree,mode)
    u=np.column_stack([x,H])
    A=(P[:,:,None]*u[:,None,:]).reshape(len(t),-1)
    scales=np.linalg.norm(A,axis=0)
    b=np.linalg.lstsq(A/scales,y-x,rcond=1.e-13)[0]/scales[:,None]
    e=y-x-A@b
    base=e.T@e/(len(e)-min(len(e)-1,len(b)))
    return dict(mode='lift',feature=mode,order=degree,rank=rank,coef=b.reshape(P.shape[1],u.shape[1],2),
        base=base,err=np.array([np.sqrt(np.mean(e**2))]),scale=np.sqrt(np.trace(base)/2.))
def lifted(t,b):
    from markov_response import basis
    V=(basis(t,b['order'],b['feature'])@b['coef'].reshape(len(b['coef']),-1)).reshape(len(t),-1,2)
    return np.eye(2)+V[:,:2,:].transpose(0,2,1),b['base']+V[:,2:,:].transpose(0,2,1)@V[:,2:,:]

def verify():
    import markov_periodic as mp
    rows=[]
    for n in (256,1024,10000):
        d=training(3500088600+n,n)
        t,x,y,z=d
        for hidden in (False,True):
            start=time.perf_counter()
            b=identify(d,hidden)
            elapsed=time.perf_counter()-start
            v=b['coef']
            F,Q=evaluate(t,b)
            pred=np.empty_like(y)
            U=t*t
            J=linearize(U,x,pred,z,v,hidden)
            if hidden:
                test=np.max(abs(pred-y))
                assert test<1.e-10
            else:
                test=np.max(abs(pred-(F@x[:,:,None])[:,:,0]))
                assert test<1.e-10
            rng=np.random.default_rng(n+123)
            w=rng.normal(0.,.001,v.shape);eps=1.e-5
            a=np.empty_like(y);c=np.empty_like(y)
            linearize(U,x,a,z,v+eps*w,hidden);linearize(U,x,c,z,v-eps*w,hidden)
            err=abs((a-c)/(2.*eps)-J@w).max()
            assert err<1.e-7
            pb=pair(d,hidden=hidden)
            r=np.arange(min(n,80))
            check=np.array([mp.unpack(mp.matrices(*(theta**2)))for theta in t[r]])
            s=abs(F[r]-check[:,0]).max();u=abs(Q[r]-check[:,1]).max()
            if hidden:assert max(s,u)<1.e-11
            row=dict(n=n,hidden=int(hidden),time=elapsed,scale=v[8],simulation=test,difference=err,
                     F_error=s,Q_error=u,pair=pb['err'][-1],pair_scale=pb['scale'])
            print(row,flush=True);rows.append(row)
        test=lifted_fit(d,3,2)
        F,Q=evaluate(t,test)
        assert np.linalg.eigvalsh(Q).min()>0.
    save('markov_rivals_check',rows)
if __name__=='__main__':verify()
