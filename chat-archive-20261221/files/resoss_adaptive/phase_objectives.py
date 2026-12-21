"""The same charge-two network, trained with other conditional angular objectives."""
from orientation import *
from scipy.special import i0e,i1e,expit

def losses(o,h,kind):
    # hF = x + i y, h=(a+ib), F=(u+iv).
    a=h.real;b=h.imag;u=o[:,0];v=o[:,1]
    x=a*u-b*v
    if kind=='von':
        # log(I0(|hF|))-Re(hF) is the exact circular log loss, up to a constant.
        radius=abs(h)*np.hypot(u,v)
        ratio=np.divide(i1e(radius),radius*i0e(radius),out=np.full_like(radius,.5),where=radius>1.e-12)
        coef=ratio*(a*a+b*b)
        return np.log(i0e(radius))+radius-x,np.column_stack([coef*u-a,coef*v+b])
    if kind=='contrast':
        # Simulator sample vs a uniform eight-angle mixture on the orbit.
        rot=np.exp(2j*np.pi*np.arange(8)/8)
        H=h[:,None]*rot
        z=H.real*u[:,None]-H.imag*v[:,None]
        T=expit(z)
        p=expit(-x)
        loss=np.logaddexp(0.,-x)+np.logaddexp(0.,z).mean(1)
        return loss,np.column_stack([-p*a+(H.real*T).mean(1),p*b-(H.imag*T).mean(1)])
    raise KeyError(kind)
def grad(x,h,w,kind):
    y,a,b=sc.forward(x,w)
    loss,v=losses(y,h,kind)
    v/=len(x)
    s=(v@w[4].T)*(1.-b*b)
    t=(s@w[2].T)*(1.-a*a)
    return [x.T@t,t.sum(0),a.T@s,s.sum(0),b.T@v,v.sum(0)]
def train(z,scale,seed,kind,h=32,steps=60,rows=480,lr=.003):
    anchors,f=z
    x=(f-scale[0])/scale[1]
    n,r,p=x.shape
    assert rows%r==0
    rng=np.random.default_rng(seed)
    w=sc.init(p,h,2,rng)
    v=[np.zeros_like(a) for a in w];u=[q.copy() for q in v]
    for j in range(steps):
        ix=rng.integers(0,n,size=rows//r)
        gs=grad(x[ix].reshape(rows,p),anchors[ix].reshape(-1),w,kind)
        step=lr*(.03+.485*(1+np.cos(np.pi*j/steps)))
        for i,q in enumerate(gs):
            v[i]=.9*v[i]+.1*q
            u[i]=.999*u[i]+.001*q*q
            w[i]*=1-.01*step
            w[i]-=step*v[i]/(1-.9**(j+1))/(np.sqrt(u[i]/(1-.999**(j+1)))+1.e-8)
    assert all(np.isfinite(q).all() for q in w)
    return w
def verify():
    g=np.random.default_rng(249000000)
    x=g.normal(size=(180,8))
    h=g.normal(size=180)+1j*g.normal(size=180);h[0]=0.
    w=sc.init(8,14,2,g)
    out={}
    for kind in ('contrast','von'):
        e=[]
        for i in range(6):
            d=[g.normal(size=a.shape) for a in w]
            def L(t):
                y=sc.forward(x,[a+t*b for a,b in zip(w,d)])[0]
                return losses(y,h,kind)[0].mean()
            gs=grad(x,h,w,kind)
            v=sum((a*b).sum() for a,b in zip(d,gs))
            e.append(abs(v-(L(1.e-6)-L(-1.e-6))/2.e-6))
        out[kind]=max(e)
        assert max(e)<2.e-8
    record('phase_losses_check',out)
    print(out)
if __name__=='__main__':verify()
