"""Independent finite differences, dense Gaussian likelihoods, and quadrature checks."""
from common import np,save
from scipy.special import logsumexp
from period_core import S
from posterior_gate import AMP
from ends_geo_dev import pair
from ends_audit_direct import _mass
from mixture_limit import legendre
import ends_geo_model as model
import ends_geo_block as block
import ends_geo_linear as implicit
import ends_geo_quadrature as quad

def physical(r,phi,m,h,first,eps):
    """Vectorized perturbations around the deterministic free orbit."""
    d=2*S+S+5
    pert=np.r_[np.eye(d),-np.eye(d),np.zeros((1,d))]*eps
    v=pert[:,:2*S].reshape(-1,2,S)
    c=pert[:,2*S:3*S]
    gam=pert[:,3*S:3*S+2];det=pert[:,3*S+2:3*S+4]
    t=pert[:,-1,None]
    omega=2.*np.pi*np.array([1.,m])/S
    z=r*np.exp(1j*phi)
    q=np.sqrt(2.)*z.real[None,:];p=-np.sqrt(2.)*z.imag[None,:]
    y=0.
    for j in range(S):
        if not j%2:y=y+q*np.sqrt(2.)/(S//2)*np.exp(-1j*omega*j)
        f=np.stack([m*q[:,0]**(m-1)*q[:,1],q[:,0]**m],axis=1)
        kick=t*AMP*h/S*(.5 if first and j==0 else 1.)
        a=omega+det*h/S+c[:,j,None]*np.array([1.,m])*np.sqrt(h/S)
        p=np.exp(-2.*gam*h/S)*(p-kick*f)+2.*np.sqrt(h/S)*v[:,:,j]
        q,p=np.cos(a)*q+np.sin(a)*p,np.cos(a)*p-np.sin(a)*q
    def chart(y):
        a=np.stack([abs(y),np.angle(y*np.exp(-1j*phi))],axis=-1).reshape(len(y),4)
        return a
    M=np.stack([chart(y),chart((q-1j*p)/np.sqrt(2.))],axis=1)
    J=(M[:d]-M[d:2*d])/(2.*eps)
    C=(M[:d]-2.*M[-1]+M[d:2*d])/(2.*eps**2)
    return J,C

def check_physical(m,first):
    rng=np.random.default_rng(3003000000+10*m+int(first))
    r=rng.uniform(.7,1.3,2);phi=rng.uniform(-np.pi,np.pi,2)
    h=.063;K=2;k=0 if first else 1
    pilot=dict(r=np.tile(r,(1,K,1)),phase=np.tile(phi,(1,K,1)),df=np.zeros((1,2)))
    M,D,R=(a[0,k]for a in model.geometry(pilot,m,K*h))
    J,C=physical(r,phi,m,h,first,1.e-4)
    heat=J[:2*S];clock=J[2*S:3*S];damp=J[3*S:3*S+2];det=J[3*S+3]
    worst=0.
    for index,A in enumerate((heat,clock)):
        H=A[:,0];U=A[:,1]-H
        target=np.stack([H.T@H,U.T@U,U.T@H])
        worst=max(worst,np.max(abs(target-M[:,:,:,index])))
    hd=np.max(abs(damp[:,0].sum(0)-D[:,0]))
    ht=np.max(abs(J[-1]-R[:2]))
    hv=np.max(abs(det-R[2:]))
    hc=np.max(abs(C[2*S:3*S,0].sum(0)-D[:,2]))
    hh=np.max(abs(C[:2*S,0].sum(0)-D[:,1]))
    assert max(hd,ht,hv,worst)<1.e-8 and max(hc,hh)<2.e-5
    return dict(m=m,first=int(first),damping=hd,endpoint=ht,detune=hv,
               covariance=worst,bias_heat=hh,bias_clock=hc)

def assemble(pilot,geom,slot,m,tau,speed,shared,sign):
    """Independent covariance construction using 8-by-12 noise maps."""
    M,D,R=(a[0]for a in geom)
    y=pilot['obs'][0];r=pilot['r'][0]
    a=pilot['phase'][0];K=len(r);eps=tau/K
    g=implicit._gradient(pilot['r'],pilot['phase'],m,AMP,eps)[0]
    state=slot[0,:,0]
    heat,gamma,sens=np.repeat(state[:,:3].T,2,axis=1)
    obs=r.repeat(2,axis=1)
    obs[:,1::2]=a
    cov=[];means=[];off=[];jac=0.
    for k in range(K):
        Rk=r[k].repeat(2)
        detune=R[k,3]
        f=sign*np.exp(-eps/12.*(m*m*heat[0]/r[k,0]**2+heat[2]/r[k,1]**2
                                 +(0. if shared else 2.*m*m*speed)))
        J=f*g[k]+np.diag(-eps*(gamma+.5*heat/Rk**2)*np.array([1.,0.,1.,0.]))
        I=np.eye(4);L=J/12.
        jac+=np.linalg.slogdet(I-.5*J)[1]
        H=D[k,:,0]*gamma+D[k,:,1]*heat+D[k,:,2]*speed+D[k,:,3]*sens+f*R[k,0]
        B=eps*(-gamma*Rk+.5*heat/Rk)*np.array([1.,0.,1.,0.])+f*R[k,1]
        change=J@(y[k]-obs[k])
        means.append([H+.5*change-L@B,B+change])
        off.append([R[k,2]-L@detune,detune])
        v=M[k,:,:,:,0]*heat[:,None]+speed*M[k,:,:,:,1]*(
          np.ones((4,4))if shared else np.kron(np.eye(2),np.ones((2,2))))
        var=sens/np.where(np.arange(4)%2==0,1.,Rk**2)
        radial=Rk**2*(eps*speed)**2/180.*np.array([1.,0.,m**4,0.])
        P=np.block([[v[0],v[2].T],[v[2],v[1]]])
        A=np.block([[I-L,-L],[L,I+L]])
        F=np.r_[I-J*.5,-I-J*.5]
        G=np.r_[I,-I]
        cov.append(A@P@A.T+F@np.diag(var)@F.T+G@np.diag(radial)@G.T)
    return np.array(cov),np.array(means),np.array(off),jac

def dense(y,cov,means,off,delta,dw):
    K=len(y)
    I=np.eye(4);T=np.tile(I,(K,1))
    Q=np.zeros((K*4,K*4))
    for k in range(K):
        A=np.zeros((4*K,8));A[4*k:4*k+4,:4]=I
        A[4*k+4:]=np.tile(np.c_[I,I],(K-k-1,1))
        Q+=A@cov[k]@A.T
    def path(h):
        return (h[:,0]+np.cumsum(h[:,1],axis=0)-h[:,1]).ravel()
    x=y.ravel()-path(means);d=path(off)
    J=T.T@np.linalg.solve(Q,T)
    V=np.linalg.inv(J)
    norm=np.linalg.slogdet(Q)[1]+np.linalg.slogdet(J)[1]
    ll=[]
    for z,w in zip(delta,dw):
        b=x-z*d
        u=V@(T.T@np.linalg.solve(Q,b));r=b-T@u
        boundary=sum(_mass(u[j],np.sqrt(V[j,j]),True)for j in (0,2))
        ll.append(np.log(w)-.5*(norm+r@np.linalg.solve(Q,r))+boundary)
    rho=V[0,2]/(np.sqrt(V[0,0]*V[2,2]))
    return logsumexp(ll),rho

def check_dense(i):
    y,_,m,K,c,tau,_=pair(i,3003010000+i,1)
    y=y[:1]
    p=model.chart(y,m,tau)
    geom=model.geometry(p,m,tau)
    s=quad.candidates(p,m,tau,thermal=1,sensor=1)
    v,w=quad.clock_rule(1);d,h=legendre(5,-1.3,1.3)
    ref=quad.score(p,geom,s,m,tau,clock=1)[0]
    out=[];corr=[]
    for sign in (1.,-1.):
        ll=[]
        for shared in (0,1):
            cov,H,D,jac=assemble(p,geom,s,m,tau,v[0],shared,sign)
            value,rho=dense(p['obs'][0],cov,H,D,d,h)
            ll.append(value+jac)
            corr.append(abs(rho))
        out.append(logsumexp(ll)-np.log(2.)+s[0,:,0,3].sum()+w[0])
    err=np.max(abs(ref-out))
    assert err<1.e-7
    return dict(i=i,m=m,K=K,c=c,error=err,radial_corr=max(corr))

def check_rule(i):
    y,_,m,K,c,tau,_=pair(i,3003020000+i,3)
    p=model.chart(y,m,tau)
    z=p['z'];w=p['w'];r=np.clip(p['average'],.2,1.7)
    trend=np.sqrt(K)*tau*quad.spectrum(K)[1]
    h=quad._change(p,m,tau,AMP)
    D,prior=quad.thermal_nodes(7)
    x,v=quad._prior(24)
    def target(sig,d):
        return quad._logq(z,w,trend,h,r,sig,d,quad._damping(d),m,.8,1.)
    d=np.broadcast_to(D,(*r.shape,len(D)))
    sig=np.broadcast_to(np.exp(2*x),(*d.shape,len(x)))
    q=target(sig,d)+v+np.log(prior)[:,None]
    norm=logsumexp(q,axis=(-2,-1))
    e=0.;err=0.
    for thermal,sensor in ((1,1),(2,1),(2,2),(3,3)):
        slot=quad.candidates(p,m,tau,thermal=thermal,sensor=sensor,prior_order=7)
        t=slot[...,0];s=slot[...,2]
        mass=slot[...,3]+target(s[...,None],t)[...,0]
        err=max(err,np.max(abs(logsumexp(mass,axis=-1)-norm)))
        for j in range(2*thermal):
            a=(np.exp(q-norm[...,None,None])*np.log(d[...,None])**j).sum((-2,-1))
            b=(np.exp(mass-norm[...,None])*np.log(t)**j).sum(-1)
            e=max(e,np.max(abs(a-b))/max(np.max(abs(a)),1.))
        u=t.reshape(*r.shape,thermal,sensor)[...,0]
        dense=np.broadcast_to(np.exp(2*x),(*u.shape,len(x)))
        Q=target(dense,u)+v
        Q=Q-logsumexp(Q,axis=-1,keepdims=True)
        M=mass.reshape(*r.shape,thermal,sensor)
        M=M-logsumexp(M,axis=-1,keepdims=True)
        for j in range(2*sensor):
            a=(np.exp(Q)*x**j).sum(-1)
            b=(np.exp(M)*(.5*np.log(s.reshape(M.shape)))**j).sum(-1)
            e=max(e,np.max(abs(a-b))/max(np.max(abs(a)),1.))
    assert max(err,e)<1.e-8
    return dict(i=i,m=m,K=K,c=c,logmass=err,moments=e)

def run():
    rng=np.random.default_rng(3003030000)
    err=max(abs(implicit._det4(a)-np.linalg.det(a))for a in rng.normal(size=(2048,4,4)))
    assert err<1.e-10
    rows=[check_physical(m,b)for m in (1,2,3)for b in (False,True)]
    save('ends_geo_check_physical',rows);print('physical',rows[0],'det',err,flush=True)
    rows=[check_rule(i)for i in range(18)]
    save('ends_geo_check_rule',rows);print('rules',max(a['moments']for a in rows),flush=True)
    rows=[check_dense(i)for i in range(18)]
    save('ends_geo_check_dense',rows);print('dense',max(a['error']for a in rows),
                                          'correlation',max(a['radial_corr']for a in rows),flush=True)
if __name__=='__main__':run()
