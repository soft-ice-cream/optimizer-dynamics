"""Unbiased standardized moment labels for a fixed observed state and gains.

All statistical controls have separately computable expectations. No sample
centering across a minibatch. Features, centering, and scaling use only inputs.
"""
from coframe_proxy import *
import coframe_tangent
TRI=np.triu_indices(4,1)
def vector(a,r):
    return np.column_stack([a,np.diagonal(r,axis1=-1,axis2=-2)/np.sqrt(2.),r[:,TRI[0],TRI[1]]])
def invert(v):
    q=np.zeros((len(v),4,4))
    q[:,range(4),range(4)]=np.sqrt(2.)*v[:,4:8]
    q[:,TRI[0],TRI[1]]=v[:,8:];q[:,TRI[1],TRI[0]]=v[:,8:]
    return v[:,:4],q
def anchor(g,d):
    m,r=predict(g,d)
    cov=r-outer(m,m)
    z=g['pos'][:,-1]
    phase=z/np.maximum(abs(z),1.e-12)
    phase=np.where(abs(z)>1.e-12,phase,1.+0j)
    B=asreal(phase[:,:,None]*np.eye(2),np.zeros((len(m),2,2)))
    L=B@np.linalg.cholesky(B.swapaxes(-1,-2)@cov@B+.002*np.eye(4))
    W=np.linalg.inv(L)
    base=W@cov@W.swapaxes(-1,-2)
    return dict(m=m,L=L,W=W,base=base)
def project(y,a):
    w=(a['W']@(y-a['m'])[:,:,None])[:,:,0]
    return vector(w,outer(w,w)-a['base'])
def theoretical(m,r,a):
    w,h=normalize(m,r,a['m'],a['base'],a['L'])
    return vector(w,h-a['base'])
def absolute(v,a,floor=0.):
    """Mean and covariance in physical units. Projection only at prediction."""
    w,h=invert(v)
    mu=a['m']+(a['L']@w[:,:,None])[:,:,0]
    cov=h+a['base']-outer(w,w)
    cov=.5*(cov+cov.swapaxes(-1,-2))
    count=np.zeros(len(w),int)
    if floor>0.:
        s,p=np.linalg.eigh(cov)
        count=(s<floor).sum(-1)
        cov=(p*np.maximum(s,floor)[:,None,:])@p.swapaxes(-1,-2)
    return mu,a['L']@cov@a['L'].swapaxes(-1,-2),count
def control(h,y,a):
    v,m,r=h
    return y-project(v,a)+theoretical(m,r,a)
def setup(z,t,d):
    g=prepare(z,t,d)
    return g,anchor(g,d)
def labels(z,t,e,c,d,g,a,extra=False,anti=False):
    q=physical(z,t,e,c,d)
    y=project(stack(q['end']),a)
    res=y-project(measured(q,g,d),a)
    out=dict(res=res,raw=y)
    if extra:
        out['lab']=control(laboratory(q,g,d),y,a)
        h=coframe_tangent.predict(z,t,e,c,d)
        out['micro']=control(h,y,a)
        out['analytic']=theoretical(h[1],h[2],a)
        out['zero']=control(apply(q,prepare(z,t,d,kind=0),d),y,a)
        out['nojac']=control(apply(q,prepare(z,t,d,linear=False),d),y,a)
        for k in ('static','start'):out[k]=control(apply(q,g,d,k),y,a)
    if anti:
        u=physical(z,t,-e,-c,d)
        q['anti']=u
        b=project(stack(u['end']),a)
        out['anti']=.5*(b+y)
        out['anti_res']=.5*(res+b-project(measured(u,g,d),a))
    return out,q
def check():
    rows=[]
    for m in (1,2,3):
        for K in (2,12,36):
            d=Spec(m=m,K=K,heat=.5)
            s=3602000000+m*10000+K*10
            z,t=conditions(96,s)
            e,c=draws(len(z),d,s+1)
            g,a=setup(z,t,d)
            r,q=labels(z,t,e,c,d,g,a,True,True)
            h=theoretical(*predict(g,d),a)
            m0,C,_=absolute(h,a)
            base=abs(C+outer(m0,m0)-predict(g,d)[1]).max()
            y=stack(q['end'])
            u,v,_=absolute(r['raw'],a)
            err=max(abs(u-y).max(),abs(v).max())
            w,S=invert(r['res'])
            norm=abs(inner(r['res'],r['res'])-inner(w,w)-.5*(S*S).sum((1,2))).max()
            u,v,_=absolute(r['lab'],a)
            l,b=residual(q,g,d,'lab')
            equal=max(abs(u-l).max(),abs(v+outer(u,u)-b).max())
            row=dict(m=m,K=K,peak=q['peak'].max(),base=base,raw=err,norm=norm,lab=equal,
                     micro=abs(r['micro']-r['analytic']).max())
            print(row,flush=True)
            assert max(base,err,norm,equal,abs(h).max())<1.e-9
            if m==1 and q['peak'].max()<4.:assert row['micro']<1.e-9
            assert np.isfinite(np.stack(list(r.values()))).all()
            rows.append(row)
    save('coframe_labels_check',rows)
if __name__=='__main__':check()
