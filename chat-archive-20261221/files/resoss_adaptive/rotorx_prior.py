"""Fold-specific prior over residual angular velocity, fitted from training histories."""
from rotorx_tangent import *
from scipy.special import softmax
K=64
STEP=.2
WIDTH=2.*np.pi/(K*STEP)
CENTERS=(np.arange(K)-K//2)*WIDTH
UNIFORM=.05
PSEUDO=6.
def kernels(step,N):
    grid=2.*np.pi*np.arange(N)/N
    d=angle(grid[None,:]-step*CENTERS[:,None])
    width=step*WIDTH
    u=sum(np.exp(-.5*((d+2.*np.pi*j)/width)**2)for j in (-1,0,1))
    return u/u.mean(axis=1,keepdims=True)
def evidence(hist,N=4096,h=.08,m=2):
    x,y=map(unit_energy,hist.transpose(2,0,1))
    a=kernels(STEP,N)
    idx=(m*np.arange(N))%N
    def local(j):
        u=np.fft.fft(x[j],n=N)
        v=np.fft.fft(y[j],n=N)[:,idx]
        ell=-H*np.log(H+h-abs(u)**2)-H*np.log(H+h-abs(v)**2)
        return softmax(ell,axis=1)@a.T
    values=np.concatenate([local(j)for j in parts(len(hist),128)])
    if np.min(values)<0. or not np.isfinite(values).all():raise ArithmeticError
    return values
def fit(e):
    # Each observation is a single channel and every acquisition contributes
    # four of them, so each channel has weight one quarter.
    weights=np.full(K,1./K)
    r=(1.-UNIFORM)*e
    def criterion(w):return .25*np.log(UNIFORM+r@w).sum()+PSEUDO*np.log(w).mean()
    start=criterion(weights);old=start
    for j in range(800):
        normalizer=UNIFORM+r@weights
        counts=.25*weights*(r.T@(1./normalizer))+PSEUDO/K
        proposal=counts/counts.sum()
        change=np.max(abs(proposal-weights))
        val=criterion(proposal)
        if val<old-1.e-9:raise ArithmeticError('EM criterion decreased')
        weights=proposal;old=val
        if change<1.e-10:break
    assert np.all(weights>0) and np.isclose(weights.sum(),1.)
    return weights,dict(iterations=j+1,change=change,initial=start,criterion=val)
def run():
    from rotorx_run import partitions
    d=data('rotor2')
    e=evidence(d['hist'])
    rows=[];fit_rows=[]
    for f,held in enumerate(np.unique(d['ids'])):
        a,b,c=partitions(d,f)
        assert np.all(a.reshape(-1,4)==a[::4,None])
        w,p=fit(e[a])
        for j,rate in enumerate(CENTERS):rows.append(dict(fold=f,k=j,velocity=rate,weight=w[j]))
        fit_rows.append(dict(fold=f,held=held,rows=int(a.sum()),mode=CENTERS[np.argmax(w)],
                             average=np.dot(w,CENTERS),**p))
    write('prior_mass',rows);write('prior_fit',fit_rows)
    print('EM',len(fit_rows),'max change',max(r['change']for r in fit_rows),'minimum likelihood gain',
          min(r['criterion']-r['initial']for r in fit_rows))
def weights_matrix():
    w=np.full((24,K),np.nan)
    for r in read('prior_mass'):
        j=int(r['k']);assert CENTERS[j]==float(r['velocity'])
        w[int(r['fold']),j]=float(r['weight'])
    assert np.all(w>0)and np.allclose(w.sum(1),1.)
    return w
@lru_cache(None)
def bank(step,N):
    w=weights_matrix()
    p=UNIFORM+(1.-UNIFORM)*(w@kernels(step,N))
    assert np.min(p)>=UNIFORM and np.allclose(np.mean(p,axis=1),1.)
    return np.log(p)
if __name__=='__main__':run()
