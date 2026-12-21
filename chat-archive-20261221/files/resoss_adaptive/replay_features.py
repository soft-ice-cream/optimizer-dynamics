"""Fast evaluation of graphnet._features on records of any K>=5.
The tri-diagonal solve plus a rank-one update is algebraically equivalent
to the original dense solve. No latent simulator variable enters here.
"""
from common import *
def _local(x,r,design,process,noise,trend=0.):
    k=x.shape[-1]
    diag=(2./3.)*process+2.*noise[...,None]
    sub=np.sqrt(process[...,1:]*process[...,:-1])/6.-noise[...,None]
    rhs=np.concatenate([x[...,None],.03*r[...,None],design.swapaxes(-1,-2)],axis=-1)
    # Time first to reduce strided reads in the banded solves.
    d=np.ascontiguousarray(np.moveaxis(diag,-1,0))
    e=np.ascontiguousarray(np.moveaxis(sub,-1,0))
    w=np.moveaxis(rhs,-2,0).copy(order='C')
    for j in range(1,k):
        ratio=e[j-1]/d[j-1]
        d[j]-=ratio*e[j-1]
        w[j]-=ratio[...,None]*w[j-1]
    w[-1]/=d[-1,...,None]
    for j in range(k-2,-1,-1):
        w[j]=(w[j]-e[j,...,None]*w[j+1])/d[j,...,None]
    V=rhs.swapaxes(-1,-2)@np.moveaxis(w,0,-2)
    if trend:
        V-=V[...,1:2,:]*V[...,:,1:2]/((.03/trend)**2+V[...,1:2,1:2])
    H=V[...,2:,2:]
    return V[...,2:,0],np.diagonal(H,axis1=-2,axis2=-1),V[...,2:,1],V[...,0,0]/k,H
def extract(y,signed=False):
    if y.ndim!=4 or y.shape[2]<5 or y.shape[3]!=16 or not np.isfinite(y).all():
        raise ValueError("Expected [batch,n,K>=5,16] real observations")
    if signed:y=np.sign(y)
    n=y.shape[1]
    fft=np.fft.rfft(np.asarray(y,dtype=np.float64),axis=-1)/16.
    z=np.sqrt(2.)*fft[...,1]
    noise=np.clip(np.mean(np.abs(fft[...,4:8])**2,axis=(-2,-1)),.00025,.05)
    radius=np.sqrt(np.maximum(np.abs(z)**2-noise[...,None],.04))
    phase=np.angle(z)
    dphase=np.angle(z[...,1:]*np.conj(z[...,:-1]))
    r=.5*(radius[...,1:]+radius[...,:-1])
    mid=np.exp(1j*(phase[...,:-1]+.5*dphase))
    rel=mid[:,None,:,:]*mid[:,:,None,:].conj()
    reg=.03j*rel*r[:,None,:,:]
    eye=np.eye(n)
    reg*=(1.-eye)[None,:,:,None]
    dr=np.diff(radius,axis=-1)
    heat=np.full_like(r,.004)
    spin=heat+.06*r**2
    sr,er,tr,nr,gr=_local(dr,r,reg.real,heat,noise)
    sp,ep,tp,nt,gp=_local(r*dphase,r,reg.imag,spin,noise,.045)
    gram=gr+gp
    rhs=sr+sp+.25*tr-.5*gram.sum(-1)
    Q=np.linalg.solve(eye+.25*gram,np.broadcast_to(eye,gram.shape))
    mmse=(Q@rhs[...,None])[...,0]/np.diagonal(Q,axis1=-2,axis2=-1)
    local=np.stack((r.mean(-1)-1.,np.sqrt(noise)*8.,np.std(radius,-1)*5.,
                    np.std(dphase,-1)*3.,dphase.mean(-1)*4.,np.log1p(nr),
                    np.log1p(nt),np.mean(dr,-1)*20.),-1)
    src=np.broadcast_to(local[:,:,None,:],(*sr.shape,local.shape[-1]))
    base=np.stack((sr,sp,er,ep,tr,tp,mmse,rel.real.mean(-1),rel.imag.mean(-1)),-1)
    feats=np.concatenate((base,src,src.swapaxes(1,2)),axis=-1)
    g=np.stack((gr,gp),axis=-1)
    g*=(1.-eye)[None,None,:,:,None]
    return np.clip(feats,-30.,30.).astype(np.float32),np.clip(g,-20.,20.).astype(np.float32)
def pack(y,signed=False,batch=96):
    parts=[extract(y[j:j+batch],signed) for j in range(0,len(y),batch)]
    return tuple(np.concatenate(items,0) for items in zip(*parts))
def check():
    import graphnet
    rows=[]
    for n in (5,10):
        for k in (12,36,72):
            y=np.random.default_rng(n*100+k).standard_normal((20,n,k,16))
            for s in (False,True):
                ref=graphnet._features(y,s)
                got=pack(y,s)
                diff=[np.max(abs(x-w)) for x,w in zip(ref,got)]
                assert max(diff)<5.e-6
                rows.append(dict(n=n,k=k,signed=s,x=diff[0],gram=diff[1]))
    save('replay_feature_check',rows)
if __name__=='__main__':check()
