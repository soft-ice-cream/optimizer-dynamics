"""Independent differential and frozen Gaussian checks for initial-state control."""
from origin import *
import period_bounded as pb
def shift(d,m,f,tau,h):
    a=list(d)
    a[0]=a[0]-h*np.sqrt(2.)*f['v'].real
    a[1]=a[1]+h*np.sqrt(2.)*f['v'].imag
    x=(d[0]-1j*d[1])/np.sqrt(2.)
    t=np.sqrt(tau/(S*d[7].shape[1]))
    change=t*np.sqrt(2.*d[2]*d[3])[:,None,:,None]*(f['g'].conj()[...,None]*carriers(m)).real
    u=t*d[5][:,None,:]*(x[:,None,:].conj()*f['g']).imag
    both=mask(d)
    u[both]=u[both].sum(-1,keepdims=True)
    a[7]=d[7]-h*change
    a[8]=d[8]-h*u[...,None]
    return tuple(a)
def check_dense(d,m,tau):
    K=d[7].shape[1];eps=tau/K
    alt=[fields(d,m,tau,which)for which in ('free','fixed')]
    assert np.all(alt[1]['v']==0.)
    err=[]
    for i in range(6):
        x=(d[0][i]-1j*d[1][i])/np.sqrt(2.)
        A=np.zeros((4,2))
        for l in (0,1):
            z=1j*d[5][i,l]*x[l]
            A[2*l:2*l+2,0 if mask(d)[i] else l]=[z.real,z.imag]
        C=np.diag(np.repeat(d[2][i]*d[3][i],2))+A@A.T
        sig=np.repeat(d[6][i]**2,2)
        L=np.tri(K)
        Q=np.kron(np.eye(K),np.diag(sig))+eps*np.kron(L@L.T,C)
        R=alt[0]['R'][i]
        p=np.kron(eps*(np.arange(K)+.5),np.stack([R.real,R.imag],1).ravel())
        B=np.tile(np.eye(4),(K,1))
        for obj in alt:
            v=obj['v'][i]
            a=p-B@np.stack([v.real,v.imag],1).ravel()
            ref=(L.T@np.linalg.solve(Q,a).reshape(K,4))
            got=obj['g'][i]
            err.append(abs(ref-np.stack([got.real,got.imag],axis=-1).reshape(K,4)).max())
    return max(err)
def check_stencil(d,m,tau,t):
    rows=[]
    for mode in ('free','fixed','sensor','half','none'):
        f=fields(d,m,tau,mode)
        y,a=labels(d,m,t,tau,mode,details=True)
        x=pb.simulate(d,m,t,tau)[0]
        err=abs(x-y).max()
        h=1.e-6
        dx=(pb.simulate(shift(d,m,f,tau,h),m,t+h,tau)[0]-pb.simulate(shift(d,m,f,tau,-h),m,t-h,tau)[0])/(2*h)
        zd=d[9][...,0]+1j*d[9][...,1]
        fd=np.sum((zd.conj()*dx).real/d[6][:,None,:],axis=(1,2))
        sen=abs(fd-a[:,4]).max()
        div=0.
        for j in range(2):
            for l in range(2):
                def fun(step):
                    b=list(d)
                    b[l]=b[l].copy()
                    b[l][:,j]+=step*np.sqrt(2.)*(1.-2*l)
                    val=fields(tuple(b),m,tau,mode)['v'][:,j]
                    return val.real if l==0 else val.imag
                div=div+(fun(h)-fun(-h))/(2.*h)
        der=abs(div-f['div']).max()
        assert max(err,der)<2.e-6 and sen<5.e-5,(err,sen,der)
        rows.append(dict(m=m,tau=tau,version=mode,obs=err,sensor=sen,div=der))
    return rows
def check():
    rows=[]
    for m in (1,2,3):
        for K in (4,12,29):
            s=1900000000+m*100+K
            d=draws(24,K,m,s)
            t=np.random.default_rng(s+501).uniform(-.8,.8,len(d[0]))
            for tau in (.00003,.12):
                dense=check_dense(d,m,tau)
                assert dense<1.e-8,dense
                for r in check_stencil(d,m,tau,t):
                    rows.append(dict(K=K,dense=dense,**r))
    save('origin_check',rows)
    print({k:max(r[k]for r in rows)for k in ('dense','obs','sensor','div')})
if __name__=='__main__':check()
