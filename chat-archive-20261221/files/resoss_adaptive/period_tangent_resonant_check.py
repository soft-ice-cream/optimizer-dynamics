"""Observable and latent checks for the nonzero bounded resonance theorem.

The block estimator below is a proof device, not a known score. Reported RMS
distances to the slow martingale do not directly measure distance to the oracle.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import numpy as np
import period_bounded as bd
import period_tangent_resonant as r
from period_shift import starts,mask,smooth
from period_core import draws,S,TAU

BASE=1616500000


def sat(x):
    a=np.maximum(np.abs(x)-4.,0.)
    return np.sign(x)*(np.minimum(abs(x),4.)+a/(1.+a**4)**.25),(1.+a**4)**(-1.25)


def drift(z,m,bounded):
    a,b=z[...,0],z[...,1]
    out=1j*2.**(-.5*(m+1))*np.stack([m*a.conj()**(m-1)*b,a**m],axis=-1)
    if not bounded:return out
    hot=(np.max(abs(z),axis=-1)*np.sqrt(2.)>4.)
    if hot.any():
        phase=2.*np.pi*np.arange(S)/S
        c=np.stack([np.exp(1j*phase),np.exp(1j*m*phase)])
        q=np.sqrt(2.)*(z[hot,:,None]*c).real
        x,dx=sat(q[:,0]);y,dy=sat(q[:,1])
        f=np.stack([m*x**(m-1)*dx*y,x**m*dy],axis=1)
        out[hot]=1j/np.sqrt(2.)*np.mean(c.conj()*f,axis=-1)
    return out


def velocity(z,direction,D,A,shared):
    u=(direction*A.conj()).real/D
    v=abs(A)**2/D
    ans=u/(1.+v)
    ans[shared]=u[shared].sum(-1,keepdims=True)/(1.+v[shared].sum(-1,keepdims=True))
    return ans


def leading(data,S0,z,m,theta,tau=TAU):
    n,K=z.shape[:2];ep=tau/K
    shared=mask(data)
    D=(data[2]*data[3])[:,None,:]
    A=1j*z*data[5][:,None,:]
    R=drift(z,m,True)
    Rpoly=drift(z,m,False)
    star=velocity(z,R,D,A,shared);poly=velocity(z,Rpoly,D,A,shared)
    phase=2.*np.pi*np.arange(S)/S
    basis=(-1j*np.sqrt(2./S))*np.stack([np.exp(-1j*phase),np.exp(-1j*m*phase)])
    thermal=np.einsum("nkij,ij->nki",data[7],basis)
    W=data[8].sum(-1)/np.sqrt(S)
    W[shared,:,1]=0.

    def moment(beta):
        f=(R-A*beta)/np.sqrt(D)
        r=(thermal*f.conj()).real+beta*W
        q=abs(f)**2
        counts=beta**2
        counts[shared,:,1]=0.
        return np.sqrt(ep)*r.sum((1,2)),ep*(q+counts).sum((1,2))

    M,I=moment(star)
    M0,I0=moment(np.zeros_like(star))
    Mp,Ip=moment(poly)
    # Orthogonal loss calculated without subtracting nearly equal quantities.
    dv=poly-star
    counts=dv**2
    counts[shared,:,1]=0.
    gap=ep*(counts+abs(A*dv)**2/D).sum((1,2))
    assert np.max(abs(Ip-I-gap)/np.maximum(1.,Ip))<2.e-12

    # Reconstruct the martingale using only the measurements, theta and chi.
    size=int(np.ceil(ep**(-.5)));J=K//size
    if J<2:raise ValueError("need at least two blocks")
    block=size*ep
    avg=S0[:,:J*size].reshape(n,J,size,2).mean(2)
    prev=np.concatenate([z[:,0:1],avg[:,:-2]],axis=1)
    Rb=drift(prev,m,True)
    Ab=1j*prev*data[5][:,None,:]
    bb=velocity(prev,Rb,D,Ab,shared)
    G=(Rb-Ab*bb)/D
    slope=(-data[3]-.5*data[5]**2+1j*data[4])[:,None,:]*prev+theta[:,None,None]*Rb
    approx=(G.conj()*(np.diff(avg,axis=1)-block*slope)).real.sum((1,2))
    return M,M0,Mp,approx,I,I0,gap


def run_block(n,K,m,seed,stress):
    data=draws(n,K,m,seed)
    amp=.8
    if stress:
        data[0][:]=[4.7,4.35]
        data[1][:]=[-1.2,.8]
        amp=.2
    theta=amp*np.random.default_rng(seed+250000).choice([-1.,1.],size=n)
    y,ans,pk=r.labels(data,m,theta)
    yp,legacy,pp=bd.labels(data,m,theta)
    yc,q,u=bd.simulate(data,m,theta)
    np.testing.assert_array_equal(y,yp)
    np.testing.assert_array_equal(y,yc)
    np.testing.assert_array_equal(ans["path"],legacy["path"])
    np.testing.assert_array_equal(ans["force"],legacy["force"])
    null=data[:7]+(u,)+data[8:]
    z=starts(null,m)[:,:-1]
    assert np.max(abs(z.real*np.sqrt(2.)-q[:,:,:,0]))<2.e-10
    # Independently reconstruct the full bounded discrete carrier velocity.
    v=smooth(data,y)
    D=(data[2]*data[3])[:,None,:]
    g=velocity(v,drift(v,m,True),D,1j*v*data[5][:,None,:],mask(data))
    expected=np.sqrt(TAU/(K*S))*g
    err=np.max(abs(expected-r.direction(data,m,y)[...,0]))
    assert err<2.e-11,err
    M,M0,Mp,approx,I,I0,gap=leading(data,y,z,m,theta)
    L=ans["force_clock"];L0=ans["force"];Lp=legacy["force_clock"]
    vals=np.column_stack([(L0-M0)**2,(L-M)**2,(Lp-Mp)**2,(approx-M)**2,
                           (L-L0)**2,I0-I,(L-Lp)**2,gap,M*M,I,L*L,
                           (M-M0)**2,(M-Mp)**2])
    return vals.mean(0),np.sum(pk>4.),err


def run(n,K,m,B,stress):
    seed=BASE+500000*m+1000*K+500*int(stress)
    rows=[run_block(n,K,m,seed+b,stress) for b in range(B)]
    a=np.stack([r[0] for r in rows])
    v=a.mean(0)
    rms=np.sqrt(v[:4])
    se=a[:,:4].std(0,ddof=1)/(2.*np.sqrt(B)*rms)
    print("stress" if stress else "prior",m,K,n*B,"exits",sum(r[1] for r in rows),
          "max velocity err",f"{max(r[2] for r in rows):.2g}")
    print(" rms F FC legacy observable",np.round(rms,6),"se",np.round(se,6))
    print(" squared gaps FC-F, model, M-M0, FC-legacy, model, M-Mp",
          np.round(v[[4,5,11,6,7,12]],6),
          "M^2 I FC^2",np.round(v[8:11],6),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--m",type=int,nargs="+",default=[1,2,3])
    arg.add_argument("--K",type=int,nargs="+",default=[12,24,48,96,192])
    arg.add_argument("--blocks",type=int,default=16)
    arg.add_argument("--n",type=int,default=128)
    arg.add_argument("--stress",action="store_true")
    a=arg.parse_args()
    if a.n<1 or not 3<=a.blocks<500 or min(a.K)<12 or max(a.K)>220:
        raise ValueError("invalid seed or dimensions")
    for m in a.m:
        for K in a.K:run(a.n,K,m,a.blocks,a.stress)
