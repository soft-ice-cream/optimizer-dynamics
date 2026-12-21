"""Normalized transition experts and physically coupled reference draws.

The gate, shared across terminal angles, only sees the known conditioning
variables. Shapes of the densities are supplied at each candidate angle.
"""
from skew_dev import *
from skew_training import _matched
from skew_template import _third
from phaseop_tangent import _micro
from coframe_harmonic import _phase
from coframe_proxy import asreal
from scipy.special import logsumexp
EXPERTS=('first','second','odd','polynomial','contract','inflate','student','bias')
TENSORS=('slow','micro','local')
def tens(W,T):
    n=len(W)
    a=(W@T.reshape(n,4,16)).reshape(n,4,4,4)
    return W[:,None]@a@W.transpose(0,2,1)[:,None]
def whitencov(C):
    L=np.linalg.cholesky(C)
    return np.linalg.inv(L),np.log(np.diagonal(L,axis1=1,axis2=2)).sum(1)
def geometry(C,B):
    W,l=whitencov(C)
    u=mv(W,B)
    return W,u,-l-2.*log(2.*pi)
def tensor_score(T):
    H=np.einsum('nijk,nijk->n',T,T)/6.
    return H
@njit
def _scores(x,u,K,out):
    # x = whitened (Y-E), u = whitened second-order bias.
    n,rep=x.shape[:2]
    y=np.empty(4)
    for i in range(n):
        B=0.
        v=0.
        for l0 in range(4):
            B+=u[i,l0]*u[i,l0]
            for j in range(4):
                for k in range(4):v+=K[i,l0,j,k]**2/6.
        for r in range(rep):
            r0=0.;r1=0.;du=0.
            for j in range(4):
                a=x[i,r,j];b=a-u[i,j]
                y[j]=b
                r0+=a*a;r1+=b*b;du+=u[i,j]*b
            H=0.;L=0.
            for l0 in range(4):
                for j in range(4):
                    L-=.5*K[i,l0,j,j]*y[l0]
                    H+=y[l0]*y[j]*(K[i,l0,j,0]*y[0]+K[i,l0,j,1]*y[1]+K[i,l0,j,2]*y[2]+K[i,l0,j,3]*y[3])/6.
            c=H+L
            out[i,r,0]=-.5*r0
            out[i,r,1]=-.5*r1
            out[i,r,2]=-.5*r1+log(1.+np.tanh(np.tanh(c)))
            out[i,r,3]=-.5*r1+log(1.+c+.5*c*c)-log(1.+.5*v)
            scale=.78
            w=1./sqrt(scale)
            out[i,r,4]=-.5*r1/scale-2.*log(scale)+log(1.+np.tanh(np.tanh((H*w*w+L)*w)))
            out[i,r,5]=-.125*r0-2.*log(4.)
            out[i,r,6]=log(1.5)-4.*np.log1p(.25*r0)
            out[i,r,7]=-.5*(r1-du*du/(1.+B)+np.log1p(B))
    return out
def scores(x,u,K):
    return _scores(x,u,K,np.empty((len(x),x.shape[1],len(EXPERTS))))
def slow_features(z,t,d):
    mid=prepare(z,t,d)
    x,V,K,B=slow(z,t,d)
    W,b,l=geometry(V,B)
    v=tensor_score(tens(W,K))
    P=mid['pos'];p=sqrt(2.)*abs(P)
    amp=p.max((1,2))
    # Risk features use only known input and averaged variational quantities.
    vals=np.column_stack([feature(z,t,d),stack(z),t,
          d.heat*np.ones(len(z)),d.tau*np.ones(len(z)),clock_std(d)*np.ones(len(z)),
          d.m*np.ones(len(z)),np.ones(len(z))/d.K,
          p[:,-1],np.log1p(amp),np.minimum(amp,6.),np.maximum(amp-2.4,0.),
          np.log1p(v),np.log1p(30.*v),np.log1p(inner(b,b)),l,
          np.log1p(np.trace(V,axis1=1,axis2=2))])
    return mid,K,vals
def slow_normal(g,y,c,d):
    # Conditional covariance of each cycle's rotating thermal kick.
    # One common phase per physical impulse, independent noises for both modes.
    H=_phase(c,d.nu*sqrt(d.h),d.m)
    imp=heat_sample(g,y)
    C=np.zeros((len(c),d.K,4,4))
    for i,m in enumerate((1,d.m)):
        z=H[:,:,d.m+m-1]
        a=.25*d.factors[1][i]**2
        C[:,:,2*i,2*i]=a*(S-z.real)
        C[:,:,2*i+1,2*i+1]=a*(S+z.real)
        C[:,:,2*i+1,2*i]=C[:,:,2*i,2*i+1]=a*z.imag
    A=asreal(g['A'],g['B'])
    V=(A@C@A.transpose(0,1,3,2)).sum(1)
    return imp,V
def whiten_draw(w,V):
    return np.linalg.solve(np.linalg.cholesky(V),w[:,:,None])[:,:,0]
def bank(z,t,d,s,M=8,special=False,rounding=0):
    e,c=draws(len(z),d,s)
    q=physical(z,t,e,c,d)
    g,H,features=slow_features(z,t,d)
    real=q['phi'][:,-1]
    if rounding:
        from gate_discrete import snap,physical_features
        lam=snap(real,d,rounding)
    else:lam=real
    angle=phasor(-lam[:,None]*d.freq)
    E,V,B=base_state(z,t,d,lam)
    W,u,b=geometry(V,B)
    x=mv(W,stack(q['end']*angle)-E)
    h0,R=slow_normal(g,q,c,d)
    p,m,C=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
    slow_z=whiten_draw(h0,R)
    exact_z=whiten_draw(p-m,C)
    increments=c+(lam-real)[:,None,None]/(d.K*S*d.nu*sqrt(d.h)) if d.nu>0. else c
    bridge_z=mv(W,first(z,t,d,e,increments,lam)[0])
    thermal=np.stack([x,slow_z+u,exact_z+u,bridge_z+u],1)
    # Auxiliary normal draws independent of the simulator at this conditioning input.
    ref=np.random.default_rng(s+1000).normal(size=(len(z),M,4))
    raw=mv(W,stack(physical(z,t,-e,c,d,False)['end']*angle)-E)
    X=np.concatenate([thermal,raw[:,None],ref+u[:,None]],1)
    out=dict(X=features,peak=q['peak'],q0=inner(x,x),q1=inner(x-u,x-u))
    k0=micro(z,t,d,bridge=False)[1]
    if rounding:out['Xphysical']=physical_features(z,t,d,k0)
    V0,k=micro(z,t,d,lam)
    if abs(V-V0).max()>1.e-6:raise ValueError('conditional covariance')
    for name,h in zip(TENSORS,(H,k0,k)):
        values=scores(X,u,tens(W,h))
        out[name]=values-values[:,:,1:2]
    if special:
        out.update(z0=slow_z,z1=exact_z,z2=bridge_z,r=x-u,old=mv(W,h0),y=x,
                   K=tens(W,k),V=C,u=u,G=W)
    return out
def sample(d,n,s,M=8,extra=False,rounding=0):
    z,t=conditions(n,s)
    return join([bank(z[i:i+512],t[i:i+512],d,s+10+i//512,M,extra,rounding) for i in range(0,n,512)])
def likelihood(z,t,d,Y,size=None,step=.16,rad=9.,cut=48.,width=2.,actual=True,details=False):
    g,S0,feat=slow_features(z,t,d)
    T0=micro(z,t,d,bridge=False)[1]
    if size is None:size=max(320,128*int(np.ceil(d.m*d.nu/d.heat))) if d.nu else 1
    if d.nu==0.:
        i=np.arange(len(z));lam=np.zeros(len(z));q=np.zeros(len(z));values=Y
    else:
        # Use both the unshifted and shifted kernels, broadening the former
        # for the heavy tail. For a full grid take cut=0.
        if cut<=0.:
            i,lam,q,values=propose(z,t,d,Y,size,rad,step,0.)
        else:
            pieces=max(4,int(np.ceil(2.*rad*clock_std(d)/step)))
            U,idx,c,rot,prior=gridmix(d,size,rad,pieces)
            angle=np.linspace(-rad*clock_std(d),rad*clock_std(d),size+1)
            E,V,B=conditional(z,t,d,U)
            from skew_inference import _retain
            select=_retain(Y,rot,prior,fields(E+B,V),idx,c,cut)
            wide=_retain(Y,rot,prior,fields(E,V*width**2),idx,c,cut)
            select|=wide
            select[:,1:]|=select[:,:-1].copy()
            select[:,:-1]|=select[:,1:].copy()
            i,j=np.where(select)
            lam=angle[j];q=prior[j]
            values=stack(unstack(Y[i])*unstack(rot[j]))
    E,V,B=base_state(z[i],t[i],d,lam)
    W,u,b=geometry(V,B)
    x=mv(W,values-E)
    idx=np.r_[0,np.flatnonzero(np.diff(i))+1]
    if len(idx)!=len(z):raise ValueError('angle support')
    out=dict(X=feat,num=np.bincount(i,minlength=len(z)))
    base=b+q
    for name,h in zip(TENSORS,(S0[i],T0[i],None)):
        if h is None:
            if not actual:continue
            V0,h=micro(z[i],t[i],d,lam)
            if np.max(abs(V0-V))>1.e-5:raise ArithmeticError('variance')
        val=scores(x[:,None],u,tens(W,h))[:,0]
        out[name]=np.logaddexp.reduceat(val+base[:,None],idx,axis=0)
        if details and name=='local':out['conditional']=val
    return out
def held(z,t,d,Y,batch=32,**kwargs):
    return join([likelihood(z[i:i+batch],t[i:i+batch],d,Y[i:i+batch],**kwargs)
                 for i in range(0,len(z),batch)])
def verify():
    rows=[]
    for i,k in enumerate('BJKNO'):
        d=SPEC[k];s=3971200000+i*10000
        q=sample(d,2048,s,8,True)
        C=np.stack([q['z0'],q['z1'],q['z2']],1)
        n=len(C)
        cov=abs(np.einsum('nji,njl->jil',C,C)/n-np.eye(4)).max()
        y=q['y'];w=q['u'];r=y-w;K=q['K']
        # Recompute polynomial density including its normalization directly.
        X=contraction(K,np.broadcast_to(np.eye(4),(n,4,4)),r)
        v=np.log(1.+X+.5*X*X)-np.log(1.+.5*tensor_score(K))
        diff=abs(v-q['local'][:,0,3]).max()
        # Compare to unpruned grid, taking each candidate angle from scratch.
        test=holdout(d,s,12);z,t,Y=test['z'],test['t'],test['end'][:,0]
        size=max(320,128*int(np.ceil(d.m*d.nu/d.heat))) if d.nu else 1
        H=held(z,t,d,Y)
        F=held(z,t,d,Y,batch=4,cut=0.,rad=11.,size=2*size)
        e=np.max(np.stack([abs(guarded(H[k],Y)-guarded(F[k],Y)) for k in TENSORS]),axis=(0,1))
        row=dict(group=k,cov=cov,poly=diff,max=e.max(),student=e[6],other=np.delete(e,6).max(),
                 count=H['num'].mean(),full=len(F['num']) and F['num'].mean())
        rows.append(row);print(row,flush=True)
        assert cov<.15 and diff<1.e-9
    save('gate_experts_check',rows)
if __name__=='__main__':verify()
