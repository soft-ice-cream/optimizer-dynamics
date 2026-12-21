"""Estimate the fixed-epsilon likelihood derivative projected on unpaired learned dictionaries."""
from dynamic_response import *
from exchange import SLOPE,CLOCK
def dictionary(x,p,sc_net,kind='lean'):
    z=sc.predict(x,sc_net)
    cols=[z[f'U{p}'],z[f'H{p}'],z[f'M{p}']]
    if p==1:cols+=[z['L1']]
    else:cols+=[z[f'M{p-1}']]
    if kind=='lean':return np.column_stack(cols)
    d=np.diff(x,axis=1)
    m=x.mean(1)
    s=x@SLOPE
    r=np.sqrt(x)@SLOPE
    v=np.log(.005+(d*d).mean(1))
    qt=(x-m[:,None])@CLOCK**2/143
    if kind in ('medium','full'):
        cols+= [z[f'O{p}'],z[f'L{p}'],s,m,v,r,qt,s*s,s*m,s*v,s*s*m,s*s*v,z[f'U{p}']*s]
    if kind=='full':
        a=(sc.basis(x)-sc_net['mx'])/sc_net['sx']
        _,b,c=sc.forward(a,sc_net['w'])
        cols+=[b,c]
    if kind not in ('medium','full'):raise ValueError(kind)
    return np.column_stack(cols)
def accumulate(eps,n,seed,p,sc_net,kind='lean',reduce=True):
    assert n%2048==0
    xt=yt=xx=xy=0.
    for j in range(n//2048):
        obs,y=labels(eps,2048,seed+100*j,p,reduce)
        x=dictionary(obs,p,sc_net,kind)
        xt+=x.sum(0);yt+=y.sum(0)
        xx+=x.T@x;xy+=x.T@y
    mu=xt/n
    C=xx/n-np.outer(mu,mu)
    D=xy/n-np.outer(mu,yt/n)
    return dict(mu=mu,C=C,D=D,p=p,n=n,kind=kind)
def solve(q,ridge=.01):
    C=q['C']
    scale=np.diag(C).copy()
    return np.linalg.solve(C+ridge*np.diag(scale+1.e-16),q['D'])
def learn(inputs,weight,ridge=.01,rank=None):
    a,b=inputs
    P=solve(a,ridge);Q=solve(b,ridge)
    M=(P*weight)@Q.T
    def root(q):
        v,p=np.linalg.eigh(q['C'])
        th=np.maximum(v.max()*1.e-15,v)
        return (p*np.sqrt(th))@p.T,(p/np.sqrt(th))@p.T
    R,Ri=root(a);S,Si=root(b)
    U,v,V=np.linalg.svd(R@M@S)
    take=slice(None,rank)
    return dict(left=Ri@U[:,take]*np.sqrt(v[take]),right=Si@V[take].T*np.sqrt(v[take]),spectrum=v)
def apply(X,pair,model,sc_net):
    cols=[]
    for x,form,side in zip(X.transpose(2,0,1),pair,('left','right')):
        v=dictionary(x,form['p'],sc_net,form['kind'])-form['mu']
        cols.append(v@model[side])
    return np.stack(cols,axis=2)
def check():
    from exchange_dev import effect
    a=design(.06,1000,69000107)[0]
    b=design(.06,1000,69000207)[0]
    x=np.stack([a,b],axis=-1)
    sc_net=sc.read_model('dev_score_60')
    pair=[accumulate(.06,4096,69001000+j*500,p,sc_net,'lean') for j,p in enumerate((2,1))]
    w=matrices(.06)
    model=learn(pair,w)
    features=apply(x,pair,model,sc_net)
    pred=(features[:,:,0]*features[:,:,1]).sum(1)
    z=[(dictionary(t,u['p'],sc_net)-u['mu'])@solve(u) for u,t in zip(pair,(a,b))]
    direct=inner(z[0]*w,z[1])
    err=abs(direct-pred).max()/(1+abs(direct).max())
    assert err<1.e-8,err
    record('projection_check',dict(maxerr=err))
    print(err)
if __name__=='__main__':check()
