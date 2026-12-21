"""Weak posterior supervision using control coefficients that do NOT condition on the initial state."""
from common import *
import origin_project as op
import origin_minimum as om
import origin
import period_tangent_bound as pt
from period_shift import mask
import period_readout as pr
from posterior_gate import AMP,coupling
from posterior_moments import polynomials
from rbteacher import conditional_gate,teacher_law,posterior_mean
from period_store import load,dump
K=12
def static_law(data,m,y,tau):
    """A quadratic working likelihood for differences only, conditional on chi without x0."""
    _,_,F,G,det,nu,sig=data[:7]
    n,T=y.shape[:2]
    eps=tau/T
    z=y.transpose(0,2,1)
    radius=abs(z)
    da=np.angle(z[:,:,1:]*z[:,:,:-1].conj())
    r=np.maximum(.2,.5*(radius[:,:,:-1]+radius[:,:,1:]))
    phi=np.angle(z[:,:,:-1])+.5*da
    psi=phi[:,1]-m*phi[:,0]
    D=F*G
    coeff=eps*2.**(-.5*(m+1))
    amp=coeff*np.stack([m*r[:,0]**(m-1)*r[:,1],r[:,0]**m],axis=1)
    f=amp*np.sin(psi[:,None]);f[:,0]*=-1.
    h=amp*np.cos(psi[:,None])
    rad=np.diff(radius,axis=-1)+eps*(G[:,:,None]*r-.5*D[:,:,None]/r)
    tan=r*(da-eps*det[:,:,None])
    I=np.eye(T-1);L=np.eye(T-1,k=1)+np.eye(T-1,k=-1)
    W=eps*((2./3.)*I+L/6.)
    Q=D[:,:,None,None]*W+sig[:,:,None,None]**2*(2.*I-L)
    wr=np.linalg.solve(Q,f[...,None])[...,0]
    C=r*nu[:,:,None]
    U=Q+C[:,:,:,None]*W*C[:,:,None,:]
    B=mask(data)[:,None,None]*C[:,0,:,None]*W*C[:,1,None,:]
    V=np.concatenate([np.concatenate([U[:,0],B],-1),np.concatenate([B.swapaxes(-1,-2),U[:,1]],-1)],-2)
    wt=np.linalg.solve(V,h.reshape(n,-1,1)).reshape(n,2,T-1)
    score=(wr*rad+wt*tan).sum((1,2))
    curv=(wr*f+wt*h).sum((1,2))
    return np.column_stack([score,-curv,np.zeros(n)])
def weighted(target,law,scores,amp=AMP,k=6,mult=1.):
    P,Q=polynomials(target/amp,k)
    B=conditional_gate(law,-mult*law[:,1],k=k)
    return {a:P+(B@(amp*Q*b[:,None]-P)[...,None])[...,0]for a,b in scores.items()}
def batch(n,m,origin_seed,tau,all_labels=True,test=False):
    obs=[]
    for j in range(0,n,256):
        size=min(n-j,256)
        d=origin.draws(size,K,m,origin_seed+j//256)
        z=np.random.default_rng(origin_seed+1000+j//256).standard_normal(size)
        t,dr=coupling(z)
        y,ell=op.labels(d,m,t,tau)
        cur=static_law(d,m,y,tau)
        controls={k:ell[k]for k in ('origin','joint','heat','fixed','sensor','naive')}
        if all_labels:
            controls['minimum']=pt.generate(d,m,t,tau,mode='all')[1]
            controls['reduced']=om.labels(d,m,t,tau)[1]
        elif test:controls={'origin':ell['origin']}
        labels=weighted(t,cur,controls)
        if not test:
            known=teacher_law(d,m,y,tau)
            old={k:ell[key] for k,key in [('old','fixed'),('oldjoint','joint')]}
            if 'minimum'in controls:old.update(oldall=controls['minimum'])
            labels.update(weighted(t,known,old))
            labels.update(hard=polynomials(t/AMP,6)[0],teacher=posterior_mean(cur),oldteacher=posterior_mean(known))
            # Weak posterior limit, first moment only. The other columns remain
            # the same to isolate the effect of the O(1) Q_1(t) variation.
            W=labels['origin'].copy()
            W[:,0]=.5*AMP*(1.-(t/AMP)**2)*ell['origin']
            labels.update(weak=W)
        bag=dict(theta=t,z=z,obs=y)
        bag.update({'label_'+k:v[:,:2]for k,v in labels.items()})
        bag.update({'score_'+k:v for k,v in controls.items()})
        obs.append(bag)
    data={k:np.concatenate([x[k]for x in obs])for k in obs[0]}
    data.update(m=m,seed=origin_seed,tau=tau,amp=AMP,y=pr.features(data.pop('obs'),m,tau))
    return data
DEV=ROOT/'origin_cache'
TGRID=(.0025,.03,.12,.72)
def dev(m,i,j):
    return DEV/f'development_{m}_{i}_{j}.npz'
def run():
    for i in (1,0,2,3):
        for m in (3,1):
            for j in (-1,0,1,2):
                if dev(m,i,j).exists():continue
                seed=1902000000+m*1000000+i*120000+(j+1)*16000
                t=time.perf_counter()
                data=batch(8192 if j<0 else 2048,m,seed,TGRID[i],all_labels=j>=0,test=j<0)
                dump(dev(m,i,j),data)
                z={k:round(float(np.mean(v[:,0]**2)),7)for k,v in data.items()if k in
                  ('label_old','label_joint','label_origin','label_minimum','label_reduced','label_oldall')}
                print(m,i,j,round(time.perf_counter()-t,3),z,flush=True)
if __name__=='__main__':run()
