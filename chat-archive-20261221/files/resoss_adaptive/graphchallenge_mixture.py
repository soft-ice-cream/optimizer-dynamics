"""Classical empirical Bayes star potentials from uncoupled motion alone."""
from graphchallenge import *
from numba import njit

@njit
def stats(X,process,noise,trend):
    """Tridiagonal Gaussian elimination of increment likelihood. The second
    column integrates a Gaussian time-invariant drift with variance trend.
    """
    b,k,t=X.shape
    M=np.zeros((b,k,k))
    det=np.zeros(b)
    a=np.empty(k)
    for i in range(b):
        d=0.;q0=0.
        for j in range(t):
            q=process[i,j]
            v=(2./3.)*q+2.*noise[i]
            r=0.
            if j>0:
                h=np.sqrt(q*q0)/6.-noise[i]
                r=h/d
                v-=h*r
            d=v
            q0=q
            if d<=0.:raise ValueError("Non-positive innovation covariance")
            det[i]+=np.log(d)
            for u in range(k):
                a[u]=X[i,u,j]-(r*a[u] if j>0 else 0.)
                for w in range(u+1):
                    M[i,u,w]+=a[u]*a[w]/v
        for j in range(k):
            for u in range(j):M[i,u,j]=M[i,j,u]
        if trend>0.:
            scale=1./trend+M[i,1,1]
            det[i]+=np.log(trend*scale)
            a[:]=M[i,:,1]
            for u in range(k):
                for w in range(k):M[i,u,w]-=a[u]*a[w]/scale
    return M,det

def gaussian(A,noise,bits,cal,kind,rate,*,ito=0.,damp=.5):
    r=A[:,2]
    n=(A.shape[1]-2)//2
    dr=A[:,[0,2,3,*range(4,n+3)]];da=A[:,[1,2,*range(n+3,2*n+2)]]
    muD=cal['heat']
    if kind=='r':
        D=rate
        drift=cal['gamma']*(1.+damp*(D/muD-1.))
        V,L=stats(dr,np.full_like(r,D),noise,0.)
        E=quad(V,bits,drift,-.5*ito*D)
    elif kind=='a':
        V,L=stats(da,rate*r**2+muD,noise,cal['dtune'])
        E=quad(V,bits,0.,None)
    else:raise ValueError(kind)
    return E-.5*L[:,None]

def em(scores,pseudo=1.,steps=32):
    if scores.ndim!=2:raise ValueError("Use one score vector per observation")
    x=np.exp(scores-scores.max(1,keepdims=True))
    z=np.ones(x.shape[1])/x.shape[1]
    for j in range(steps):
        val=z[None]*x
        v=np.sum(val/val.sum(1,keepdims=True),axis=0)+pseudo
        z=v/v.sum()
    return z

def geom(y,free=False,*,mid=0.,phase=.0,atten=1.,sensor=0.):
    g=observations_geom(y)
    b,n,k=g['r'].shape
    A,bits=inputs(g)
    if free:
        A=A[:,:4]
        bits=np.empty((1,0))
    else:
        nbr=pairs(n)[0]
        if mid>0.:
            scale=np.cos(.5*g['da'][:,nbr])*mid+(1.-mid)
            scale=scale.reshape(b*n,n-1,k)
            A[:,4:n+3]*=scale;A[:,n+3:]*=scale
        A[:,4:]*=atten
        if phase>0.:
            w=1.+phase*(np.cos(.5*g['da'])-1.)
            A[:,1]*=w.reshape(b*n,k)
    noise=g['noise'].ravel()+sensor*np.mean(A[:,2]**2,axis=-1)
    return A,noise,bits

def evidence(A,noise,bits,cal,kind,cfg):
    rates=cal[kind+'_grid']
    num=[]
    for rate in rates:
        num.append(gaussian(A,noise,bits,cal,kind,rate,ito=cfg['ito'],damp=cfg['damp']))
    return np.stack(num,axis=-1)

def calibration(train,*,ito=0.,damp=.5,mid=0.,phase=0.,atten=1.,sensor=0.):
    cal=moments(train)
    cal['cfg']=dict(ito=ito,damp=damp,mid=mid,phase=phase,atten=atten,sensor=sensor)
    cal['r_grid']=np.array([.19,.47,.81,1.26,1.94,3.,4.6])*cal['heat']
    cal['a_grid']=np.array([.13,.31,.57,.93,1.42,2.04,2.9])*cal['spin']
    A,noise,bits=geom(train,True,sensor=sensor)
    for kind in ('r','a'):
        W=evidence(A,noise,bits,cal,kind,cal['cfg'])[:,0]
        cal[kind+'_mix']=em(W)
    return cal

def potential(y,cal,**overrides):
    b,n=y.shape[:2]
    cfg=dict(cal['cfg']);cfg.update(overrides)
    A,noise,bits=geom(y,**{k:cfg[k]for k in ('mid','phase','atten','sensor')})
    V=[]
    for kind in ('r','a'):
        L=evidence(A,noise,bits,cal,kind,cfg)
        E=logsumexp(L+np.log(cal[kind+'_mix']),axis=2)
        V.append(E-E[:,:1])
    U=V[0]+V[1]
    return U.reshape(b,n,-1)

def predict(y,cal,**opts):
    return bp(potential(y,cal,**opts),y.shape[1])

def run():
    rows=[]
    ntr=1024;ntest=1792
    for i in (3,1,2,0):
        tr,y,target=observations(i,start=1880300000,ntr=ntr,ntest=ntest)
        t=time.perf_counter()
        cal=calibration(tr)
        print(i,cal,round(time.perf_counter()-t,3),flush=True)
        for key,options in [('fixed',None),('null',None),('mix',{}),('mid',dict(mid=1.)),('atten',dict(atten=.965)),
                            ('thermal',dict(ito=1.)),('const',dict(damp=0.)),('phase',dict(phase=1.)),
                            ('sensor',dict(sensor=.0008))]:
            t=time.perf_counter()
            if key=='fixed':score=apply(y,lambda a:simple(a,ito=False),batch=192)
            elif key=='null':score=apply(y,lambda a:simple(a,cal,False),batch=192)
            else:score=apply(y,lambda a:predict(a,cal,**options),batch=192)
            rows.append(dict(i=i,key=key,seconds=time.perf_counter()-t,**metric(target,score)))
            print(key,round(rows[-1]['seconds'],3),round(rows[-1]['loss'],5),round(rows[-1]['auc'],5),flush=True)
        save('graphchallenge_mixture_dev',rows)

if __name__=='__main__':run()
