"""A coupled auxiliary history with a known posterior. No real data enter its score except via exact coupling."""
from systems import *
from gaussian import drift,settings,filters,mix,project,observe,loss,quad,residual
from angle_net import transform
from scipy.special import ndtri
from functools import lru_cache
from features import unit

@lru_cache(None)
def bank(mode='coarse',eps=.06):
    """All prior arrays in the same order as the angular filter bank."""
    assert mode in ('std','coarse','fixed')
    D=drift()[1]
    q=[];r=[];s=[];u=[];rev={}
    Rmat=[]
    T=2*np.eye(11)-np.eye(11,k=1)-np.eye(11,k=-1)
    for rho,wt,Q,R,U in settings(mode,eps):
        q.append(Q);r.append(np.diag(R)/[4.,1.]);u.append(U);s.append(np.sqrt((Q[0,0]*.25/eps)-D))
        comps=[]
        for var in r[-1]:
            token=float(var)
            if token not in rev:
                C=np.eye(11)*eps*D+var*T
                rev[token]=len(Rmat)
                Rmat.append((np.linalg.inv(C),np.linalg.slogdet(C)[1]))
            comps.append(rev[token])
    n=len(rev)
    return np.array(q),np.sqrt(np.array(r)),np.array(s),np.array(u),tuple(Rmat)
def bins(mode):
    if mode=='fixed':return 1,1
    if mode=='coarse':return 3,2
    if mode=='std':return 4,3
    raise KeyError(mode)
def match(u,n):
    # Uniform random number to a Gauss-Legendre mixture with its exact weights.
    cum=np.cumsum([w for x,w in quad(0,1,n)])
    return np.searchsorted(cum[:-1],np.clip(u,0.,1.))
def coupled_index(p,mode,stress):
    nr,ns=bins(mode)
    a=match((p['clock']/(1.18 if stress else 1.)-.5)/1.25,nr)
    s=match((p['sigma']-.018)/.142,ns)
    ix=((p['shared'].astype(int)*nr+a)*ns+s[:,0])*ns+s[:,1]
    return ix
def conditional(increments,aux_radius=None,mode='coarse',eps=.06):
    # The likelihood conditions on the actual (unwrapped) proxy increments.
    log=[];mu=[];att=[]
    f=filters(mode,eps)
    if aux_radius is not None:
        nr,ns=bins(mode)
        rad=bank(mode,eps)[-1]
        z=aux_radius+.1375*eps
        v=[]
        for W,det in rad:
            v.append(-.5*(np.einsum('bji,bji->bi',np.einsum('bji,jk->bki',z,W),z)+det))
        v=np.stack(v,axis=1)
    for j,(rho,prior,prec,det,F,M,V) in enumerate(f):
        a=increments[int(rho>.5)] if isinstance(increments,tuple) else increments
        ll=prior-.5*(np.einsum('ij,ij->i',a@prec,a)+det)
        if aux_radius is not None:ll+=v[:,(j//ns)%ns,0]+v[:,j%ns,1]
        log.append(ll)
        mu.append((a@F.reshape(8,-1).T).reshape(len(a),4,2))
        att.append(M)
    m,w=mix(np.stack(log,1),np.stack(mu,1),np.stack(att,0))
    return m,w
def real_predict(past,mode='coarse',eps=.06,radial=False):
    dr=np.diff(np.log(np.maximum(abs(past),1e-10)),axis=1) if radial else None
    m,w=conditional(observe(past),dr,mode,eps)
    return project(m),m,w[:,len(w[0])//2:].sum(1)
def gauss(p,a,eps,clock,tangent,radial,meas,stress,mode='coarse',perp=True):
    """All noise arguments are unit real Gaussians (meas is a pair via complex notation).
    a is the true initial envelope. Auxiliary phases start at zero; initial magnitudes are independent."""
    ix=coupled_index(p,mode,stress)
    cov,r,s,U,_=bank(mode,eps)
    # Initial phase difference is uniform even at kappa=0. Its absolute value divided by pi is uniform.
    rel=np.angle(a[:,1]*a[:,0].conj()**2)
    v=(1.-abs(rel)/np.pi)
    v=np.where(p['kappa']<0.,1.-v,v)
    det=.5+.5*p['delta']/(1.3*(2.5 if stress else 1.))
    unit_draws=np.stack([v,det],1)
    if np.any((unit_draws<=0)|(unit_draws>=1)):raise ArithmeticError('Inverse-normal endpoint')
    h=ndtri(unit_draws)@np.linalg.cholesky(U[0]).T
    scale=np.array([2.,1.])
    D=drift()[1]
    err=meas*r[ix,None,:]
    # The clock already rotates oscillator 2 at twice the fundamental rate.
    # Only tangential and sensor errors use the separate phase multipliers (2,1).
    inc=(h[:,None,:]+np.sqrt(eps)*(2*clock*s[ix,None,None]+scale*np.sqrt(D)*tangent)
                  +np.diff(err.imag,axis=1)*scale)
    radius=-.1375*eps+np.sqrt(D*eps)*radial+np.diff(err.real,axis=1)
    s0=np.zeros((len(a),1,2))
    state=np.cumsum(np.concatenate((s0,radius+1j*inc/scale),axis=1),axis=1)
    fake=abs(a[:,None])*np.exp(state)
    # Integrate future noises exactly conditional on hidden component, drift and last measurement error.
    A=[]
    P=np.array([[1.,0.],[0.,1.],[-1.,1.]])
    for j in GRID:
        angle=j*h-err[:,-1].imag*scale
        V=j*cov[ix].copy()
        V[:,0,0]+=4*r[ix,0]**2;V[:,1,1]+=r[ix,1]**2
        y=np.exp(1j*angle@P.T-.5*np.einsum('ji,bik,jk->bj',P,V,P))
        A.append(y)
    m=np.stack(A,1)
    pos,w=conditional(inc.reshape(len(a),-1),radius if perp else None,mode,eps)
    # If radius is not in likelihood, it MUST NOT enter the auxiliary inputs with its component-specific noise.
    if not perp:
        rad=-.1375*eps+np.sqrt(D*eps)*radial+.09*np.diff(meas.real,axis=1)
        state=np.cumsum(np.concatenate((s0,rad+1j*inc/scale),axis=1),axis=1)
        fake=abs(a[:,None])*np.exp(state)
    return dict(z=fake,innov=inc,rad=radius,idx=ix,posterior=pos,oracle=m,delta=m-pos,w=w)
def data(n,seed,tag='std',method='step',mode='coarse',perp=True):
    eps,stress=CASES[tag]
    p=params(n,seed,stress)
    obs=noise(p,seed+2,12)
    if method in ('step','anti','raw','rb'):
        x,rec=high(p,seed+1,eps,H,True)
        y=future(p,x[:,-1],seed,eps,method)
        w,rot=couple(p,rec,eps)
        clock=np.array(rec).reshape(H,32,n,4).sum(1)[:,:,2:]/np.sqrt(32)
    else:
        w,rot=low_independent(p,seed+1,eps)
        x,y=coarse(p,(w,rot),eps,method)
        # Replay the unwrapped normals (the principal argument is not Gaussian).
        u=np.random.default_rng(seed+1).standard_normal((H,n,6))
        u[:,p['shared'],5]=u[:,p['shared'],4]
        clock=u[:,:,4:6]
    amp,b=iso(p,eps)
    assert np.max(abs(np.exp(1j*b*clock)-rot))<1.e-11
    angle=unit(x)
    tangent=(w/amp).transpose(1,0,2)*angle[:,:-1].conj()
    meas=obs*angle.conj()/p['sigma'][:,None,:]
    q=gauss(p,init(p),eps,clock.transpose(1,0,2),tangent.imag,tangent.real,meas,stress,mode,perp)
    return (x+obs,y),q
def control_gradient(q,individual=False):
    d,g,_,tape=net.model(q['z'])
    if individual:
        # Subtracting d,g in the two score components removes the deterministic terms.
        t=q['delta'].copy()
        t[:,:,1]+=d;t[:,:,2]+=g
        return net.gradients(d,g,tape,t)
    return net.mean_grad(d,g,tape,q['delta'],0.)
def check_proxy():
    from gaussian import predict_filter
    net.select('old')
    errors=[]
    for tag in ['std','stress']:
        for method in ['step','avg','band']:
            for i,mode in enumerate(('coarse','std','fixed')):
                (x,y),q=data(128,30600000+100*i,tag,method,mode)
                # Exact agreement with original main sampler and independent angular implementation.
                if method in ('step','avg'):
                    s=net.batch(128,30600000+100*i,tag=='stress','step',None) if method=='step' else net.batch(128,30600000+100*i,tag=='stress',None,'avg')
                    errors.append(abs(s-net.gradient((x,y))).max())
                errors.append(abs(control_gradient(q,True).mean(0)-control_gradient(q)).max())
                errors.append(abs(real_predict(x,mode)[0]-predict_filter(x,mode)[0]).max())
                e=np.exp(1j*q['innov']/np.array([2.,1.]))
                z=unit(q['z'])
                errors.append(abs(z[:,1:]*z[:,:-1].conj()-e).max())
                errors.append(abs(q['w'].sum(1)-1).max())
    assert max(errors)<2e-11
    print('proxy max',max(errors))
    record('proxy_check',dict(max_error=max(errors)))
if __name__=='__main__':check_proxy()
