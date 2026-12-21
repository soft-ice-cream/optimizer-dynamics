"""Direct, slow verification using a dense Jacobian and complex-step trace.

The physical model, derivatives, observation map and independent noise ordering
are implemented here without the tangent recursion or its covariance helpers.
Every independent Gaussian coordinate is perturbed, including unused tail noise.
"""
from common import np,save,time,sys
S=32

def physical_sample(d,theta,m,tau,pair):
    q,p,F,gam,det,nu,sig,xi,clk,err=d
    K=xi.shape[1]
    nc=1 if pair else 2
    z=np.concatenate([xi[0].transpose(0,2,1).ravel(),
                      clk[0,:,:nc].transpose(0,2,1).ravel(),err[0].ravel()])
    x=np.stack([q[0],p[0]],axis=1).ravel()
    return dict(initial=x,F=F[0],gam=gam[0],det=det[0],nu=nu[0],sig=sig[0],
                m=m,tau=tau,K=K,nc=nc,theta=np.asarray(theta)),z

def saturate(z):
    # Holomorphic extension on either side of the C3 splice.
    pos=z.real>4.
    neg=z.real<-4.
    s=np.where(neg,-1.,1.)
    r=np.where(pos|neg,s*z-4.,0.)
    a=1.+r**4
    val=np.where(pos|neg,s*(4.+r*a**(-.25)),z)
    return val,a**(-1.25),-5.*s*r**3*a**(-2.25)

def observation_map(z,initial,F,gam,det,nu,sig,m,tau,K,nc,theta):
    n=len(z)
    L=K*S
    h=tau/L
    a=np.exp(-2.*gam*h)
    b=np.sqrt(-F*np.expm1(-4.*gam*h))
    count=(2+nc)*L
    xi=z[:,:2*L].reshape(n,L,2)
    clocks=z[:,2*L:count].reshape(n,L,nc)
    noise=z[:,count:].reshape(n,K,2,2)
    y=sig[None,None,:,None]*noise
    angle=2.*np.pi/S*np.array([1.,m])+h*det+np.sqrt(h)*nu*clocks
    co=np.cos(angle)
    si=np.sin(angle)
    phase=2.*np.pi/S*np.arange(S)[:,None]*np.array([1.,m])
    C=2.*np.sqrt(2.)/S*np.stack([np.cos(phase),-np.sin(phase)],axis=-1)
    C[1::2]=0.
    jac=np.zeros((L,n,4,4),dtype=z.dtype)
    src=np.zeros((L,n,4,2+nc),dtype=z.dtype)
    force=np.zeros((L,n,4,2),dtype=z.dtype)
    q,p=np.broadcast_to(initial.reshape(2,2),(n,2,2)).transpose(2,0,1)
    for j in range(L):
        y[:,j//S]+=C[j%S][None,:,:]*q[...,None]
        gain=-h*(.5 if j==0 else 1.)*a
        xm,xd,xdd=saturate(q[:,0])
        ym,yd,ydd=saturate(q[:,1])
        u=m*xm**(m-1)*xd
        du=m*xm**(m-1)*xdd+m*(m-1)*xm**max(0,m-2)*xd*xd
        ff=np.column_stack([u*ym,xm**m*yd])
        hess=np.stack([du*ym,u*yd,u*yd,xm**m*ydd],axis=1).reshape(n,2,2)
        d=gain*ff
        momentum=a*p+d*theta+b*xi[:,j]
        c=co[:,j]
        s=si[:,j]
        q,p=c*q+s*momentum,c*momentum-s*q
        for l in range(2):
            w=2*l
            e=np.column_stack([s[:,l],c[:,l]])
            jac[j,:,w:w+2,::2]=e[:,:,None]*(gain[l]*theta[l]*hess[:,l][:,None])
            jac[j,:,w:w+2,w]+=np.column_stack([c[:,l],-s[:,l]])
            jac[j,:,w:w+2,w+1]=a[l]*e
            src[j,:,w:w+2,l]=b[l]*e
            dst=2+(l if nc==2 else 0)
            src[j,:,w:w+2,dst]=np.sqrt(h)*nu[l]*np.column_stack([p[:,l],-q[:,l]])
            force[j,:,w:w+2,l]=e*d[:,l,None]
    # Dense transposed sensitivity of all observations, reverse through the path.
    ny=4*K
    adj=np.zeros((n,ny,4),dtype=z.dtype)
    J=np.zeros((n,ny,count+ny),dtype=z.dtype)
    J[:,:,count:]=np.diag(np.tile(np.repeat(sig,2),K))
    B=np.zeros((n,ny,6),dtype=z.dtype)
    for j in range(L-1,-1,-1):
        local=adj@src[j]
        J[:,:,2*j:2*j+2]=local[:,:,:2]
        J[:,:,2*L+nc*j:2*L+nc*(j+1)]=local[:,:,2:]
        B[:,:,:2]+=adj@force[j]
        adj=adj@jac[j]
        if j%2==0:
            for l in range(2):
                u=4*(j//S)+2*l
                adj[:,u:u+2,2*l]+=C[j%S,l]
    B[:,:,2:]=adj
    return y.reshape(n,ny),J,B

def solution(z,cfg):
    y,J,B=observation_map(z,**cfg)
    jt=J.swapaxes(1,2)
    w=jt@np.linalg.solve(J@jt,B)
    return y,J,B,w

def direct(d,m,theta,tau,pair,chunk=24):
    cfg,z=physical_sample(d,theta,m,tau,pair)
    y,J,B,w=solution(z[None],cfg)
    h=1.e-20
    div=np.zeros(6)
    for j in range(0,len(z),chunk):
        b=np.arange(j,min(j+chunk,len(z)))
        ii=np.arange(len(b))
        a=np.broadcast_to(z,(len(b),len(z))).astype(np.complex128)
        a[ii,b]+=1j*h
        W=solution(a,cfg)[3]
        div+=np.sum(W[ii,b,:].imag,axis=0)/h
    score=z@w[0]-div
    obs=y.reshape(1,cfg['K'],2,2)
    yc=obs[:,:,:,0]+1j*obs[:,:,:,1]
    return yc,score,div,abs(J@w-B).max(),np.linalg.slogdet(J[0]@J[0].T)[1]

def case(m,K,tau,pair,hot,s):
    import duoinit_core as dc
    data=dc.draws(1,K,m,s,tau,clock='shared' if pair else 'independent')
    t=np.random.default_rng(s+1).uniform(-.8,.8,2)
    if hot:
        # Deterministic path stress, outside the prior's typical scale.
        data[7][0,0,0,1]=6./np.sqrt(-data[2][0,0]*np.expm1(-4.*data[3][0,0]*tau/(K*S)))
        data[7][0,0,1,1]=-5./np.sqrt(-data[2][0,1]*np.expm1(-4.*data[3][0,1]*tau/(K*S)))
    y,l=dc.labels(data,m,t,tau,details=True)
    s0=time.perf_counter()
    obs,ref,div,err,ld=direct(data,m,t,tau,pair)
    z=np.r_[l['minimum'][0],l['initial_qp'][0]]
    duration=time.perf_counter()-s0
    if hot:assert l['peak'][0]>4.
    diff=abs(ref-z)
    row=dict(m=m,K=K,tau=tau,shared=int(pair),stress=int(hot),seed=s,t1=t[0],t2=t[1],
            peak=l['peak'][0],y=abs(y-obs).max(),constraint=err,det=abs(l['logdet'][0]-ld),
            gain_error=diff[:2].max(),initial_error=diff[2:].max(),div_max=abs(div).max(),elapsed=duration)
    print(K,m,pair,hot,'time',round(duration,3),'errors',row['y'],row['constraint'],row['det'],row['gain_error'],row['initial_error'],flush=True)
    assert max(row[k]for k in ('y','constraint','det','gain_error','initial_error'))<1.e-7,row
    return row
def cases():
    base=2401000000
    i=0
    for K,tau,hot in ((1,.72,False),(2,.0025,False),(2,.72,True),(12,.0025,False),(12,.72,False)):
        for m in (1,2,3):
            for flag in (False,True):
                yield (m,K,tau,flag,hot,base+4*i)
                i+=1
def run(worker=0,total=1):
    rows=[]
    for j,c in enumerate(cases()):
        if j%total!=worker:continue
        rows.append(case(*c))
        save('duoinit_dense_'+str(worker),rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
