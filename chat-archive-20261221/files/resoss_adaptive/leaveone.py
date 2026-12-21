"""Exact leave-one-trajectory-out prediction for a ridge correction to the affine query.
Training uses a paired posterior control in the RHS. Each lag has its own two complex coefficients."""
from corrector import *
def scales():
    with np.load(ROOT/'frozen_features.npz') as z:return z['mean'],z['sd']
def matvec(a,x):return (a@x[...,None])[...,0]
def Hblocks(X,W,Y):
    # Z_i W T_i^T for all i, where Z_i applies row X_i in both coordinate blocks.
    n=len(X);d=X.shape[1]
    return np.stack([np.einsum('bi,bi->b',X@a,Y) for a in W.reshape(2,d,2,d).transpose(0,2,1,3).reshape(4,d,d)],1).reshape(n,2,2)
def twosolve(Q,b):
    a=Q[:,0,0];c=Q[:,0,1];d=Q[:,1,0];e=Q[:,1,1]
    det=a*e-c*d
    assert abs(det).min()>1.e-12
    return np.stack([e*b[:,0]-c*b[:,1],a*b[:,1]-d*b[:,0]],1)/det[:,None]
def loo(z,ms,total_reg=128.,alpha=.85):
    assert total_reg>0
    x=design(z['x'],ms)
    y=design(z['f'],ms) if alpha else None
    n,d=x.shape
    K=system(x,z['y'])
    V=np.linalg.inv(n*K+total_reg*np.eye(2*d))
    b=coef_y(z)[:,:,1:]
    w=n*matvec(V,zscore(z,ms,alpha))
    pred=np.empty_like(b)
    auxiliary=np.zeros_like(b)
    for j in range(4):
        A=z['y'][:,j,0]
        C=np.ones((n,2,2),complex)
        C[:,0,1]=A;C[:,1,0]=A.conj()
        H0=Hblocks(x,V[j],x)
        rhs=x@w[j].reshape(2,d).T-matvec(H0,b[:,j])
        if alpha:
            F=Hblocks(x,V[j],y)
            G=Hblocks(y,V[j],y)
            rhs+=alpha*matvec(F,z['v'][:,j])
        pred[:,j]=twosolve(np.eye(2)-H0@C,rhs)
        if alpha:
            err=matvec(C,pred[:,j])-b[:,j]
            auxiliary[:,j]=y@w[j].reshape(2,d).T+matvec(F.conj().transpose(0,2,1),err)+alpha*matvec(G,z['v'][:,j])
    l=lin(pred,b)
    if alpha:l-=alpha*lin(auxiliary,z['v'])
    v=quadratic(pred,z['y'])
    lam=float(np.clip(l.mean()/max(v.mean(),1.e-12),0.,1.))
    return dict(w=w,scale=lam,pred=pred,aux=auxiliary,signal=l,size=v)
def pair_loo(z,ms,total_reg=128.,alpha=.85):
    # Dynamic selection in the triangle conv{0, no control, paired control}.
    u=loo(z,ms,total_reg,0.)
    v=loo(z,ms,total_reg,alpha)
    # Use unbiased holdout scores for both models. Even for u, use proxy holdout when possible.
    # u has no auxiliary predictions, so use its own direct response for this candidate.
    a=u['size'].mean();c=v['size'].mean()
    b=.5*(quadratic(u['pred']+v['pred'],z['y']).mean()-a-c)
    K=np.array([[a,b],[b,c]])
    h=np.array([u['signal'].mean(),v['signal'].mean()])
    cand=np.array([[0.,0.],[u['scale'],0.],[0.,v['scale']]])
    l=float(np.clip((h[0]-h[1]+c-b)/max(1e-12,a+c-2*b),0.,1.))
    v0=np.linalg.lstsq(K,h,rcond=1e-12)[0]
    if v0.min()>=0 and v0.sum()<=1:cand=np.vstack((cand,v0))
    cand=np.vstack((cand,[l,1.-l]))
    cost=((cand@K)*cand).sum(1)-2*cand@h
    z=cand[np.argmin(cost)]
    return z[0]*u['w']+z[1]*v['w'],z,u,v
def check():
    ms=scales()
    z=dataset(53,31300000,'std','band')
    e=[]
    for reg in (2.,128.):
        for alpha in (0.,.85):
            a=loo(z,ms,reg,alpha)
            e.append(abs(a['w']-fit(z,ms,reg/len(z['x']),alpha)).max())
            for j in (0,5,15,40,52):
                sub=take(z,np.arange(len(z['x']))!=j)
                b=fit(sub,ms,reg/len(sub['x']),alpha)
                x=take(z,slice(j,j+1))
                r=ridge_pred(b,x['x'],ms)
                s=ridge_pred(b,x['f'],ms)
                e.append(abs(r-a['pred'][j]).max())
                if alpha:e.append(abs(s-a['aux'][j]).max())
                v=lin(r,coef_y(x)[:,:,1:])-alpha*lin(s,x['v'])
                e.append(abs(v-a['signal'][j]).max())
    assert max(e)<1.e-10
    record('leave_one_check',dict(direct_refits=20,max_error=max(e)))
    print('exact vs refits',max(e))
if __name__=='__main__':check()
