"""Classical spatial regression, widely linear regression, AR and dynamic mode baselines."""
from rotorx_drop import *
def raw_pair(z):return np.column_stack([unit(z),z])
def gaussian_pair(z,variance):
    x=.5*abs(z)**2/variance
    return np.column_stack([z*(.5*np.sqrt(np.pi/variance))*(i0e(x)+i1e(x)),z])
def regress(Y,F,Q,penalty=.1):
    n,k,p=F.shape
    V=F.transpose(0,2,1).conj()
    g=V@F+penalty*np.eye(p)
    beta=np.linalg.solve(g,V@Y[:,:,None])[:,:,0]
    mean=(Q*beta).sum(1)
    e=Y-(F@beta[:,:,None])[:,:,0]
    sr=(np.sum(abs(e)**2,axis=1)+penalty*np.sum(abs(beta)**2,axis=1))/(k-p)
    leverage=np.sum(Q*np.linalg.solve(g,Q.conj()[:,:,None])[:,:,0],axis=1).real
    return gaussian_pair(mean,(1.+leverage)*sr)
def spatial(y,o,penalty=.1):
    cov=y.transpose(0,2,1).conj()@y+penalty*np.eye(4)
    C=cov[:,1:,1:]
    beta=np.linalg.solve(C,cov[:,1:,[0]])
    mean=(o[:,None,:]@beta)[:,0,0]
    errors=y[:,:,0]-(y[:,:,1:]@beta)[:,:,0]
    variance=(cov[:,0,0]-(cov[:,0,1:]*beta[:,:,0]).sum(1)).real
    leverage=(o[:,None,:]@np.linalg.solve(C,o.conj()[:,:,None]))[:,0,0].real
    return np.column_stack([angular(mean,variance*(1.+leverage)),mean]),errors
def ar(y,o,h,penalty=.1):
    pred,errors=spatial(y,o,penalty)
    d=np.sum(errors[:,1:]*errors[:,:-1].conj(),axis=1)/(penalty+np.sum(abs(errors[:,:-1])**2,axis=1))
    d=d/np.maximum(1.,abs(d)/.98)
    z=pred[:,1]+errors[:,-1]*d**h
    ev=np.mean(abs(errors[:,1:]-d[:,None]*errors[:,:-1])**2,axis=1)
    variance=ev*((1.-abs(d)**(2*h))/(1.-abs(d)**2))
    return gaussian_pair(z,variance)
def dmd(y,o,h,penalty=.1):
    a=y[:,:-1];b=y[:,1:]
    c=a.transpose(0,2,1).conj()
    transition=np.linalg.solve(c@a+penalty*np.eye(4),c@b)
    radius=abs(np.linalg.eigvals(transition)).max(1)
    transition/=np.maximum(1.,radius[:,None,None]/.99)
    residual=b-a@transition
    sigma=(residual.transpose(0,2,1).conj()@residual+penalty*np.eye(4))/(H-5)
    cov=sigma.copy();mu=y[:,[-1]]@transition
    for _ in range(1,h):
        mu=mu@transition
        cov=sigma+transition.transpose(0,2,1).conj()@cov@transition
    beta=np.linalg.solve(cov[:,1:,1:],cov[:,1:,[0]])[:,:,0]
    out=mu[:,0,0]+np.sum((o-mu[:,0,1:])*beta,axis=1)
    var=(cov[:,0,0]-(cov[:,0,1:]*beta).sum(1)).real
    return gaussian_pair(out,var)
def baselines(v,o,rot,a,quality,x,y,m,h):
    Y=v[:,:,:,1];X=v[:,:,:,0]
    O=o[:,:,1];U=o[:,:,0]
    raw=Y[:,:,0]
    out={}
    for j,r in enumerate((0.,.01,.1,1.)):
        out['spatial'+str(j)]=spatial(Y,O,r)[0]
    out['ols']=raw_pair(out['spatial0'][:,1])
    out['last_aligned']=raw_pair(raw[:,-1])
    out['constant']=raw_pair(raw.mean(1))
    z=unit(Y[:,:,1:])
    phase=(unit(raw)[:,:,None]*z.conj()*unit(O)[:,None,:]).mean((1,2))
    out['transport']=np.column_stack([phase,phase])
    out['ar']=ar(Y,O,h,.1)
    out['dmd']=dmd(Y,O,h,.1)
    out['wide']=regress(raw,np.concatenate([Y[:,:,1:],Y[:,:,1:].conj()],axis=2),
                       np.concatenate([O,O.conj()],axis=1),.1)
    out['cross']=regress(raw,np.concatenate([Y[:,:,1:],unit(X[:,:,1:])**m],axis=2),
                         np.concatenate([O,unit(U)**m],axis=1),.1)
    for j,r in enumerate((.01,.1,1.)):
        p=posterior(Y,O,temporal(h,.2),penalty=r)
        out[f'reg{j}']=static(p)
    return {k:z*rot[:,None]for k,z in out.items()}
def context(v,o,rot,a,quality,x,y,m,h):
    # Express observations in a canonical direction for each transducer
    # and each band. The network receives its own local statistics plus
    # permutation-invariant summaries across the three peers.
    pin=unit(v[:,-1])
    r=v*pin.conj()[:,None,:,:]
    q=o*pin[:,1:].conj()
    ph=unit(r);A=np.log(abs(r).clip(.005,10.))
    features=[]
    for length in (3,6,H):
        p=ph[:,-length:]
        step=(p[:,1:]*p[:,:-1].conj()).mean(1)
        for f in (step,p.mean(1),r[:,-length:].mean(1)):features.extend([f.real,f.imag,abs(f)])
        features.extend([A[:,-length:].mean(1),A[:,-length:].std(1)])
    per=np.concatenate(features,axis=2)
    extra=np.concatenate([q.real,q.imag,unit(q).real,unit(q).imag,
                   np.log(abs(q).clip(.005,10.))],axis=2)
    peer=np.concatenate([per[:,1:],extra],axis=2)
    feats=[per[:,0],peer.mean(1),peer.std(1),quality[:,:1],np.log(np.clip(quality[:,1:],1.e-9,1.))/9.]
    for z in (x,y):
        prior=z['mean'];cov=z['spatial'];scale=np.sqrt(cov.diagonal(axis1=1,axis2=2).real)
        corr=cov/(scale[:,None,:]*scale[:,:,None])
        strength=abs(corr[:,0,1:])
        diag=[np.log1p(z['a']),np.log1p(z['b']),np.angle(z['c']),
              np.log(np.maximum(1.e-12,z['prior'])),np.log(np.maximum(1.e-12,z['conditional'])),
              abs(prior[:,0]),abs(prior[:,1:]).mean(1),np.mean(strength,axis=1),np.max(strength,axis=1)]
        feats.append(np.stack(diag,axis=1))
    feats+=[np.full((len(r),1),h/8.),np.full((len(r),1),np.log2(h)/3.)]
    anchor=pin[:,0,1]*rot
    out=np.concatenate(feats,axis=1).clip(-12.,12.)
    if not np.isfinite(out).all():raise ArithmeticError
    return out.astype('f'),anchor
