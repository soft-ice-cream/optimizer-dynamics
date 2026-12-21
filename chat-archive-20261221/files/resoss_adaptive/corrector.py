"""Paired posterior controls and shrinkage in the prediction metric, using the same observable histories."""
from proxy import *
from proxy_dev import score_aux
from angles import fixed,stats
import angle_net as ann
def features(x,coef,label,style='corr_r'):
    h=stats(x)
    f=fixed(h,style) if style!='hist' else ann.encode(x,np.ones((len(x),4),complex))['hist'].astype(float)
    return dict(x=f,base=coef,y=label)
def join(zs):
    return {k:np.concatenate([z[k] for z in zs]) for k in zs[0]}
def take(z,ix):
    return {k:v[ix] for k,v in z.items()}
def block(n,seed,tag,method,mode='coarse',style='corr_r',radial=True):
    # method=test generates high test paths without a control or any simulation-only feature
    if method=='test':
        eps,stress=CASES[tag]
        x,m=levels.sample(n,seed,stress,'raw',None,eps)
        q=None
    else:(x,m),q=data(n,seed,tag,method,mode,perp=radial)
    c,_,post=real_predict(x,mode,CASES[tag][0],radial)
    ans=features(x,c,transform(x,m),style)
    ans['post']=post
    if q is not None:
        ans['f']=fixed(stats(q['z']),style) if style!='hist' else ann.encode(q['z'],np.ones((n,4),complex))['hist'].astype(float)
        ans['v']=score_aux(q)
    return ans
def dataset(n,seed,tag,method,mode='coarse',style='corr_r',radial=True):
    return join([block(min(n-i,512),seed+100*(i//512),tag,method,mode,style,radial) for i in range(0,n,512)])
def design(x,ms):
    return np.column_stack([np.ones(len(x)),ann.norm(x,ms)])
def score(x,b):
    return np.stack([x.T@b[:,:,0],x.T@b[:,:,1]],-1).transpose(1,2,0).reshape(4,-1)/len(x)
def system(x,y):
    """Sample covariance of the two-column complex query design, separately for each lag."""
    a=y[:,:,0]
    C=x.T@x/len(x)
    R=[]
    for h in range(4):
        q=x.T@(x*a[:,h,None])/len(x)
        R.append(np.block([[C,q],[q.conj().T,C]]))
    return np.stack(R)
def coef_y(z,direct=False):return z['y'] if direct else residual(z['base'],z['y'])
def zscore(z,ms,alpha=0.,direct=False):
    b=score(design(z['x'],ms),coef_y(z,direct)[:,:,1:])
    if alpha!=0.:
        assert not direct
        b-=alpha*score(design(z['f'],ms),z['v'])
    return b
def fit(z,ms,penalty,alpha=0.,direct=False):
    K=system(design(z['x'],ms),z['y'])
    b=zscore(z,ms,alpha,direct)
    return np.linalg.solve(K+penalty*np.eye(K.shape[-1]),b[...,None]).squeeze(-1)
def ridge_pred(w,x,ms):
    return (design(x,ms)@w.reshape(8,-1).T).reshape(len(x),4,2)
def quadratic(u,m):
    d,g=u.transpose(2,0,1)
    return abs(d)**2+abs(g)**2+2*(d.conj()*g*m[:,:,0]).real
def lin(u,b):return (u.conj()*b).real.sum(-1)
def calibrate(z,predict,alpha=0.,bylag=False,upper=1.):
    # Holdout data. predict(x) is fixed independently of z.
    u=predict(z['x'])
    a=lin(u,coef_y(z)[:,:,1:])
    if alpha:a-=alpha*lin(predict(z['f']),z['v'])
    v=quadratic(u,z['y'])
    if bylag:return np.clip(a.mean(0)/np.maximum(1e-12,v.mean(0)),0.,upper)[None,:,None]
    return float(np.clip(a.mean()/max(1e-12,v.mean()),0.,upper))
def verify():
    net.select('old')
    z=dataset(128,31000000,'std','step')
    ms=ann.center(z['x'])
    a=.85;rho=.6
    w=fit(z,ms,rho,a)
    zr=coef_y(z)
    u=ridge_pred(w,z['x'],ms)
    f=ridge_pred(w,z['f'],ms)
    A=system(design(z['x'],ms),z['y'])
    b=zscore(z,ms,a)
    q=(w.conj()*(A@w[...,None]).squeeze(-1)).real.sum(1)
    u1=quadratic(u,z['y']).mean(0)
    l=(w.conj()*b).real.sum(1)
    v=lin(u,zr[:,:,1:])-a*lin(f,z['v'])
    change=loss(z['base']+u,z['y'])-loss(z['base'],z['y'])
    errors=[abs(q-u1).max(),abs(l-v.mean(0)).max(),
         abs(change-quadratic(u,z['y'])+2*lin(u,zr[:,:,1:])).max(),
         abs((A@w[...,None]).squeeze(-1)+rho*w-b).max()]
    assert max(errors)<1e-10
    val=block(128,31001000,'std','test')
    p=ridge_pred(w,val['x'],ms)
    d,g=(val['base']+p).transpose(2,0,1)
    X,Y,_=val['y'].transpose(2,0,1)
    e=abs(loss(val['base']+p,val['y'])-abs(d+g*X-Y)**2).max()
    assert e<1e-11
    record('corrector_check',dict(ridge_error=max(errors),direct_score=e))
    print(max(errors),e)
if __name__=='__main__':verify()
