"""A learned rotational integral. Two real scalar coefficients for each clock hypothesis."""
from compact import contractions,sc
from clock_likelihood import *
def basis(W,B,D):
    t=abs(W)**2
    r=abs(B)
    A=W*W
    div=8.+t+.5*D
    return A/div,-B/div,[np.log1p(t),np.log1p(r),np.log1p(D),(A*B.conj()).real/(1.+r*t),
                            (t-D)/(1.+D),t/div,r/div]
def coordinates(X,eps,lam):
    return contractions(X,eps,lam,True)
def features(z):
    h,W,B,D,wp,bp,dp,wi,bi,di,p,ll,I,v,lock,C,rate=z
    i,j,fi=basis(W+wi,B+bi,D+di)
    a,b,fs=basis(W+wp,B+bp,D+dp)
    channel=np.column_stack([1.-p,1.-p,p,p])
    H=np.column_stack([i,j,a,b])*h[:,None]
    long=fi+fs+[p,np.clip(ll/6,-6,6),lock,I,v,C,rate,np.log1p(abs(W)),np.log1p(abs(wp)),np.log1p(abs(wi))]
    return H,np.column_stack(long),channel
def basic(z):
    return (z[0]*z[2]).sum(1)
def integrate(z,directions=12):
    h,W,B,D,wp,bp,dp,wi,bi,di,p,ll,I,v,lock,C,rate=z
    u=np.exp(2j*np.pi*np.arange(directions)/directions)
    def calc(w,b):
        val=(w[:,None]*u-.25*b[:,None]*(u*u)).real
        q=np.exp(val-val.max(1,keepdims=True))
        return h*(q@(u.conj()**2))/q.sum(1)
    return (1.-p)*calc(W+wi,B+bi)+p*calc(W+wp,B+bp)
def forward_net(z,model):
    H,f,u=z
    t=sc.forward((f-model['mx'])/model['sx'],model['w'])[0]
    return (H*(u+t)).sum(1)
def loss_grad(z,y,w):
    A,x,p=z
    t,a,b=sc.forward(x,w)
    q=t+p
    e=(A*q).sum(1)-y
    v=(A*e.conj()[:,None]).real/len(y)
    j=(v@w[4].T)*(1.-b*b)
    k=(j@w[2].T)*(1.-a*a)
    return .5*(abs(e)**2).mean(),[x.T@k,k.sum(0),a.T@j,j.sum(0),b.T@v,v.sum(0)]
def train(z,y,seed,steps=600,width=24,lr=.003,rows=480,L=1):
    A,F,P=z
    mx,sx=F.mean(0),F.std(0)+1.e-6
    X=(F-mx)/sx
    rng=np.random.default_rng(seed)
    w=sc.init(X.shape[1],width,A.shape[1],rng)
    u=[np.zeros_like(x) for x in w];v=[x.copy() for x in u]
    assert len(A)%L==0 and rows%L==0
    for j in range(steps):
        ix=rng.integers(0,len(X)//L,size=rows//L)
        ix=(L*ix[:,None]+np.arange(L)).ravel()
        _,gs=loss_grad((A[ix],X[ix],P[ix]),y[ix],w)
        step=lr*(.03+.485*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q
            u[i]=.999*u[i]+.001*q*q
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(u[i]/(1-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(a).all() for a in w)
    return dict(mx=mx,sx=sx,w=w)
def checks():
    x=paths(512,604000000,.06,.5,'raw')[:,0]
    z=features(coordinates(x,.06,.5))
    y=score(x,.06,.5)
    m=train(z,y,604000100,steps=10)
    w=m['w']
    g=np.random.default_rng(604000200)
    r=np.exp(1j*g.normal(size=(len(x),1,2)))
    q=(r[:,0,1]*r[:,0,0].conj()**2)**2
    a=coordinates(x*r,.06,.5)
    v=forward_net(z,m)
    equiv=abs(forward_net(features(a),m)-q*v).max()
    t=z[0],(z[1]-m['mx'])/m['sx'],z[2]
    loss,gs=loss_grad(t,y,w)
    err=[]
    for _ in range(5):
        d=[g.normal(size=u.shape) for u in w]
        def L(s):return loss_grad(t,y,[b+s*c for b,c in zip(w,d)])[0]
        err.append(abs((L(1.e-6)-L(-1.e-6))/2.e-6-sum((b*c).sum() for b,c in zip(gs,d))))
    out=dict(gradient=max(err),loss=abs(.5*np.mean(abs(v-y)**2)-loss),equivariance=equiv)
    assert max(out.values())<1.e-7
    print(out);record('learn_integral_check',out)
if __name__=='__main__':checks()
