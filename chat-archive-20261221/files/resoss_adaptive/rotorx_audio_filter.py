"""Circular slow relative phase with Gaussian drift, diffusion and wrapped observations."""
from rotorx_core import *
from scipy.special import logsumexp,expit,softmax
TAU=2.*np.pi
GRID=tuple((v,d,s)for v in (.0025,.04,.36)for d in (0.,.0025,.04,.25)for s in (0.,.01))
def wrap(x):return (x+np.pi)%TAU-np.pi
def relative(history,current,m):
    x,y=history.transpose(2,0,1)
    r=unit(y)*unit(x).conj()**m
    ref=unit(current)**m
    ax=rms(x)[:,None];ay=rms(y)[:,None]
    def factor(scale,a):return np.clip((scale/np.maximum(abs(a),1.e-20))**2,.1,10.)
    # A relative phase observation has error eta_y - m eta_x. The factor
    # 1/5 fixes the equal-amplitude noise convention on order two training.
    ratio=(m*m*factor(ax,x)+factor(ay,y))/5.
    next_y=np.median(abs(y[:,-3:]),axis=1,keepdims=True)
    future=(m*m*factor(ax,current)+factor(ay,next_y))/5.
    return r,ref,ratio,future
def noise(v,ratio):return np.clip(v*ratio,1.e-5,2.)
def posterior(r,ref,R,Rf,D,S,width=8,turns=3,gaps=HORIZONS):
    """Kalman updates conditioned on lifted angles, with top-weight pruning.

    All branches share their covariance. The optional omission bound includes
    both the finite winding range and discarded branches at each step.
    """
    n,H0=r.shape
    if R.shape!=(n,H0)or Rf.shape!=(n,len(gaps))or ref.shape!=Rf.shape:raise ValueError('shape')
    good=abs(r)>.5
    observed=np.angle(r)
    angle0=np.zeros((n,width));speed=np.zeros((n,width))
    logprob=np.full((n,width),-np.inf);logprob[:,0]=0.
    P=np.zeros(n);C=np.zeros(n);V=np.full(n,S,dtype=float)
    present=np.zeros(n,bool)
    prior_loss=np.full(n,-np.inf)
    evidence=np.zeros(n)
    shift=TAU*np.arange(-turns,turns+1)
    for t in range(H0):
        if t:
            angle0+=speed
            P+=2.*C+V+D
            C+=V
        first=good[:,t]&~present
        use=np.flatnonzero(good[:,t]&present)
        if first.any():
            angle0[first]=observed[first,t,None]
            P[first]=R[first,t];C[first]=0.;V[first]=S
        present|=first
        if not len(use):continue
        a=angle0[use]
        w=speed[use]
        dx=wrap(observed[use,t,None]-a)
        total=P[use]+R[use,t]
        if np.min(total)<=0.:raise ArithmeticError
        innovation=(dx[:,:,None]+shift).reshape(len(use),-1)
        scores=(logprob[use,:,None]-.5*(dx[:,:,None]+shift)**2/total[:,None,None]).reshape(len(use),-1)
        keep=np.argpartition(-scores,width-1,axis=1)[:,:width]
        chosen=np.take_along_axis(scores,keep,axis=1)
        norm=logsumexp(chosen,axis=1)
        np.put_along_axis(scores,keep,-np.inf,axis=1)
        dropped=np.logaddexp.reduce(scores,axis=1)
        # For wrapped innovations in [-pi,pi], compare the two omitted
        # tails with a geometric series. The wrapped Gaussian is highest
        # at zero; bound that series too, irrespective of the missing paths.
        ratio=np.exp(-2.*np.pi**2/total)
        max_likelihood=np.log1p(2.*ratio/(1.-ratio))
        tail=np.log(2.)-.5*((2*turns+1)*np.pi)**2/total
        tail-=np.log1p(-np.exp(-4.*(turns+1)*np.pi**2/total))
        remaining=np.logaddexp(np.logaddexp(dropped,tail),prior_loss[use]+max_likelihood)
        prior_loss[use]=remaining-norm
        logprob[use]=chosen-norm[:,None]
        evidence[use]+=norm-.5*np.log(TAU*total)
        dw=np.take_along_axis(innovation,keep,axis=1)
        parent=keep//len(shift)
        ka=P[use]/total;kv=C[use]/total
        angle0[use]=np.take_along_axis(a,parent,axis=1)+ka[:,None]*dw
        speed[use]=np.take_along_axis(w,parent,axis=1)+kv[:,None]*dw
        V[use]-=kv*C[use]
        P[use]=R[use,t]*ka
        C[use]=R[use,t]*kv
    h=np.asarray(gaps)
    var=P[:,None]+2.*h*C[:,None]+h*h*V[:,None]+D*h+Rf
    if var.min()<-1.e-9:raise ArithmeticError('Variance')
    damp=np.exp(-.5*np.maximum(0.,var))
    state=char(angle0[:,:,None]+speed[:,:,None]*h)
    phase=np.einsum('ik,ikh->ih',np.exp(logprob),state)
    mean=ref*phase*damp*present[:,None]
    err=2.*damp*expit(prior_loss)[:,None]*(abs(ref)>.5)
    if not np.isfinite(mean).all()or not np.isfinite(err).all()or abs(mean).max()>1.000001:raise ArithmeticError
    return mean,evidence,err
def best_linear(r,ref,R,Rf,D,S,gaps=HORIZONS):
    use=abs(r)>.5
    n,k=r.shape
    t=np.arange(k)
    elapsed=abs(t[:,None]-t)
    K=np.exp(-.5*(D*elapsed+S*elapsed**2+R[:,:,None]+R[:,None,:]))
    K*=use[:,:,None]*use[:,None,:]
    K[:,t,t]=1.
    horizon=k-1+np.asarray(gaps)[None,:]-t[:,None]
    goal=np.exp(-.5*(D*horizon+S*horizon**2+R[:,:,None]+Rf[:,None,:]))*use[:,:,None]
    w=np.linalg.solve(K,goal)
    return bound(ref*np.einsum('ni,nij->nj',r,w))
def smoothing(r,ref,gaps=HORIZONS):
    """24 conventional causal exponential averages, with or without drift."""
    designs=[]
    t=r.shape[1]-1-np.arange(r.shape[1])
    use=abs(r)>.5
    for window in (0,3,6,12):
        if window:
            a=r[:,-window:]
            vel=np.angle(np.sum(a[:,1:]*a[:,:-1].conj(),axis=1))
        else:vel=np.zeros(len(r))
        aligned=r*char(vel[:,None]*t)
        link=ref*char(vel[:,None]*np.asarray(gaps))
        for g in (.03,.08,.17,.3,.5,.8):
            w=use*(1.-g)**t
            weight=w/np.maximum(w.sum(1,keepdims=True),1.e-15)
            designs.append(link*np.sum(weight*aligned,axis=1,keepdims=True))
    return np.stack(designs,axis=2)
def estimates(history,current,m,arms=('dynamic','frozen','map','linear','smooth')):
    r,ref,a,b=relative(history,current,m)
    out={};report={}
    if 'smooth'in arms:out['smooth']=smoothing(r,ref)
    for key in arms:
        if key=='smooth':continue
        values=[];lik=[];error=[]
        for v,D,S in GRID:
            s=noise(v,a);query=noise(v,b)
            if key=='linear':z=best_linear(r,ref,s,query,D,S)
            else:
                if key=='frozen':D,S=0.,S+D/(H-1)
                if key not in ('dynamic','frozen','map'):raise KeyError(key)
                z,l,e=posterior(r,ref,s,query,D,S,width=1 if key=='map'else 8)
                lik.append(l);error.append(e)
            values.append(z)
        out[key]=np.stack(values,axis=2)
        if lik:
            logp=np.stack(lik,axis=1)
            e=np.stack(error,axis=2)
            out[key+'_prior']=np.einsum('nhk,nk->nh',out[key],softmax(logp,axis=1))
            report[key+'_error']=e
    return out,report
