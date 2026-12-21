"""Complex-step validation in the triangular (effective heat, sensor, clock) chart.

Computes the physical log-density derivative and the divergence of the chosen
invisible transport directly from dense observation matrices. The evaluation
does not use the initial-state or covariance recursions in duoinit_light.
"""
from common import np,time,save,sys
from duoinit_dense import physical_sample,saturate,observation_map,S
from duoinit_light import labels
from duo_physics import velocity,draws
from efficiency_audit_tail import zero_tail
from origin_project import labels as scalar_project
from duoinit_core import contract
import duo_physics as ph

EPS=1.e-20

def chart(z,initial,theta,cfg,physical):
    """Return the effective heat and rows d for log p(U,clock,err|X)."""
    g=cfg['gam']
    m=cfg['m']
    h=cfg['tau']/(cfg['K']*S)
    nc=cfg['nc']
    n=len(z)
    nt=cfg['K']*S
    p0=2*nt
    p1=p0+nc*nt
    heat=z[:,:p0].reshape(n,nt,2)
    clk=z[:,p0:p1].reshape(n,nt,nc)
    angle=(np.array([1.,m])*2.*np.pi/S+h*cfg['det']+np.sqrt(h)*cfg['nu']*clk)
    cos=np.cos(angle)
    sin=np.sin(angle)
    a=np.exp(-2.*g*h)
    b=np.sqrt(-cfg['F']*np.expm1(-4.*g*h))
    q=initial[:,0::2]
    p=initial[:,1::2]
    out=np.empty_like(heat)
    d=np.empty_like(heat)
    for j in range(nt):
        x,xp,_=saturate(q[:,0])
        y,yp,_=saturate(q[:,1])
        f=np.column_stack([m*x**(m-1)*xp*y,x**m*yp])
        d[:,j]=-a/b*h*(.5 if j==0 else 1.)*f
        if physical:
            out[:,j]=heat[:,j]+theta*d[:,j]
            u=out[:,j]
        else:
            out[:,j]=heat[:,j]-theta*d[:,j]
            u=heat[:,j]
        v=a*p+b*u
        q,p=cos[:,j]*q+sin[:,j]*v,cos[:,j]*v-sin[:,j]*q
    return np.concatenate([out.reshape(n,p0),z[:,p0:]],axis=1),d.reshape(n,p0)

def clock_response(d,m,y,tau,pair):
    """Independent dense frozen angular solve for unit gains and initial basis."""
    x=(d[0][0]-1j*d[1][0])/np.sqrt(2.)
    r=abs(x)
    unit=x/r
    K=y.shape[1]
    eps=tau/K
    h=eps/S
    tang=2.**(-.5*(m+1))*(unit[1]*unit[0].conj()**m).real*np.array([m*r[0]**(m-1)*r[1],r[0]**m])
    L=(r*d[5][0])[:,None] if pair else np.diag(r*d[5][0])
    sig=d[6][0]
    G=np.diag(d[2][0]*d[3][0])+L@L.T
    R=np.diag(tang)
    j=np.arange(K)+1.
    weight=np.minimum.outer(j,j)
    V=np.kron(np.eye(K),np.diag(sig**2))+eps*np.kron(weight,G)
    P=np.zeros((K,2,6))
    P[:,:,:2]=eps*(j-.5)[:,None,None]*R
    for l in range(2):
        P[:,l,2+2*l]=-unit[l].imag/np.sqrt(2.)
        P[:,l,3+2*l]=-unit[l].real/np.sqrt(2.)
    coef=np.linalg.solve(V,P.reshape(2*K,6)).reshape(K,2,6)
    u=np.sqrt(h)*(L.T@np.cumsum(coef[::-1],axis=0)[::-1])
    speed=velocity(d,m,y,tau)[0,:,:L.shape[1]]
    frozen=np.sqrt(h)*L.T@np.linalg.solve(G,R)
    rate=np.diag(G)/sig**2
    if pair:rate=np.array([rate.mean()])
    a=np.arccosh(1.+.5*eps*rate)
    taper=1.-np.cosh((j-.5)[:,None]*a)/np.cosh((K+.5)*a)
    u[:,:,:2]+=taper[:,:,None]*(speed-frozen)
    return np.repeat(u,S,axis=0).reshape(-1,6)

def direct(d,m,t,tau,pair,y):
    cfg,z=physical_sample(d,t,m,tau,pair)
    x=cfg['initial']
    # Re-express the true nonlinear trajectory as a linear system at fixed U.
    flat,force=chart(z[None],x[None],t[None],cfg,True)
    nt=cfg['K']*S
    l=2*nt
    r=l+cfg['nc']*nt
    selected=np.r_[0:l,r:len(z)]
    null_cfg=dict(cfg,theta=np.zeros(2))
    yz,jac,direct_x=observation_map(flat,**null_cfg)
    J=jac[0][:,selected]
    P=direct_x[0,:,2:]
    plus=J.T@np.linalg.solve(J@J.T,np.eye(len(J)))
    moves=clock_response(d,m,y,tau,pair)
    rclock=np.zeros((6,len(z)),complex)+flat
    rclock[:,l:r]+=1j*EPS*moves.T
    yclock,Jclock,_=observation_map(rclock,**null_cfg)
    sens=yclock.imag/EPS
    volume=np.einsum('ji,aij->a',plus,Jclock[:,:,selected].imag/EPS)
    source=np.zeros((len(selected),6))
    source[:l:2,0]=force[0,0::2]
    source[1:l:2,1]=force[0,1::2]
    # For each force-gain direction choose Pi d. The conditional Gaussian
    # clock transport includes the derivative of the conditional mean in
    # ker(J), in addition to the constraint-preserving minimum-norm part.
    # Its trace in eta is zero by cyclicity, since J Pi = 0.
    rhs=sens.T-J@source
    rhs[:,2:]-=P
    rmean=np.linalg.solve(J@J.T,J@flat[0,selected])
    tangent=np.einsum('aij,i->ja',Jclock[:,:,selected].imag/EPS,rmean)
    w=source+plus@rhs-(tangent-plus@(J@tangent))
    err=J@w-sens.T
    err[:,2:]+=P
    # trace(Pi d') = -trace(J d' J^+) because d' is strictly triangular.
    # Freeze J^+, perturb each column, and differentiate d in chart coordinates.
    u=np.zeros((len(J),len(z)),complex)+flat
    u[:,selected]+=1j*EPS*plus.T
    _,step=chart(u,x[None],t[None],cfg,False)
    for k in range(2):volume[k]-=np.sum(J[:,k:l:2]*(step[:,k:l:2].imag/EPS))
    # Six independent log-density derivatives along the prescribed transports.
    state=np.zeros((6,len(z)),complex)+flat
    state[:,selected]+=1j*EPS*w.T
    state[:,l:r]-=1j*EPS*moves.T
    initial=x+1j*EPS*np.eye(6)[:,2:]
    theta=t+1j*EPS*np.eye(6)[:,:2]
    gaussian,_=chart(state,initial,theta,cfg,False)
    logp=-.5*np.sum(gaussian**2,axis=1)
    v=logp.imag/EPS+volume
    obs=yz.reshape(1,cfg['K'],2,2)
    yc=obs[:,:,:,0]+1j*obs[:,:,:,1]
    return v,abs(err).max(),abs(y-yc).max(),abs(volume).max()

def run():
    rows=[]
    for i,(K,tau,hot)in enumerate(((2,.0025,False),(2,.72,True),(12,.0025,False),(12,.03,False),(12,.12,False),(12,.72,False),(12,.72,True))):
        for m in (1,2,3):
            for shared in (False,True):
                s=2461000000+10000*i+100*m+10*int(shared)
                d=draws(1,K,m,s,tau,clock='shared' if shared else 'independent')
                t=np.random.default_rng(s+1).uniform(-.8,.8,2)
                if hot:
                    d[7][0,0,:,1]=np.array([6.,-5.])/np.sqrt(-d[2][0]*np.expm1(-4.*d[3][0]*tau/(K*S)))
                for blind in (False,True):
                    start=time.perf_counter()
                    y,e=labels(d,m,t,tau,blind=blind)
                    dc=zero_tail(d) if blind else d
                    v,ce,ye,vol=direct(dc,m,t,tau,shared,y)
                    err=abs(v-np.r_[e['minimum'][0],e['initial_qp'][0]])
                    rows.append(dict(m=m,tau=tau,K=K,seed=s,shared=int(shared),hot=int(hot),blind=int(blind),
                                     peak=e['peak'][0],gains=err[:2].max(),init=err[2:].max(),y=ye,
                                     constraint=ce,div_max=vol,elapsed=time.perf_counter()-start))
                    if hot:assert e['peak'][0]>4.
                    assert max(err.max(),ye,ce)<2.e-7,(rows[-1],v,err)
            print(m,tau,K,hot,'max',*[max(r[k]for r in rows)for k in ('gains','init','y','constraint')],flush=True)
            save('duoinit_light_dense',rows)
def diagonal():
    rows=[]
    for i,tau in enumerate((.0025,.03,.12,.72)):
        for m in (1,2,3):
            s=2462000000+10000*i+100*m
            d=draws(128,12,m,s,tau)
            t=np.random.default_rng(s+1).uniform(-.8,.8,128)
            for blind in (False,True):
                x,e=labels(d,m,t[:,None],tau,mode='joint',blind=blind,details=True)
                y,p=ph.labels(d,m,t[:,None],tau,blind=blind)
                z,v=scalar_project(zero_tail(d)if blind else d,m,t,tau)
                init=contract(e['initial_no_clock'],e['field'],e['div']).sum(1)
                clock=contract(e['initial_clock'],e['field'],np.zeros_like(e['div'])).sum(1)
                check=dict(y=max(abs(x-y).max(),abs(y-z).max()),fc=abs(e['fc']-p['fc']).max(),
                           init=abs(init-v['initial']).max(),clock=abs(clock-v['clock_delta']).max(),
                           minimum=abs(e['minimum'].sum(1)-v['joint']).max(),reduced=abs(e['reduced'].sum(1)-v['origin']).max())
                assert max(check.values())<1.e-8,check
                rows.append(dict(m=m,tau=tau,seed=s,n=len(t),blind=int(blind),**check))
    save('duoinit_light_diagonal',rows)
    print('Diagonal max',*[max(r[k]for r in rows)for k in check])
if __name__=='__main__':{'run':run,'diagonal':diagonal}[sys.argv[1]]()
