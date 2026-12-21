"""Dense direct covariance and exact-score composition checks for the matrix correction."""
from common import *
from period_core import draws,S
from period_tangent_bound import resonant_speed
from period_shift import mask,clock_stats
from period_bounded import simulate,_local
import period_flow_kernel as fk
from counterexample_taper import shrink
import counterexample_joint as joint
def test(m,K,share,stress,i):
    tau=[.72,.006,.000072][i]
    seed=1855000000+100000*m+100*K+10*int(share)+3*int(stress)+i
    d=draws(2,K,m,seed,clock='shared' if share else 'independent')
    if stress:
        d[0][0]=[4.5,-4.6]
        d[1][0]=[.2,.4]
    t=np.array([-.35,.04])
    y,l,peak=joint.labels(d,m,t,tau)
    R,A,D,C,sig,both=joint.geometry(d,m)
    z=(d[0]-1j*d[1])/np.sqrt(2.)
    phase=2.*np.pi*np.arange(S)[None,:,None]/S*np.array([1.,m])[None,None,:]
    q=np.sqrt(2.)*(np.exp(1j*phase)*z[:,None]).real
    a=np.maximum(0.,abs(q)-4.)
    r=np.sign(q)*(np.minimum(4.,abs(q))+a/(1.+a**4)**.25)
    b=(1.+a**4)**(-1.25)
    forces=np.stack([m*r[...,0]**(m-1)*r[...,1]*b[...,0],r[...,0]**m*b[...,1]],axis=-1)
    RR=(1j*np.exp(-1j*phase)*forces).mean(1)/np.sqrt(2.)
    errR=np.max(abs(R-RR.view(float).reshape(2,4)))
    v,base=joint.frozen(d,m,tau)
    H=np.tri(K);ep=tau/K
    dense=[]
    for j in (0,1):
        Q=ep*np.kron(H@H.T,C[j])+np.kron(np.eye(K),np.diag(sig[j]**2))
        signal=ep*np.kron(H.sum(1),R[j])
        c=np.kron(H,A[j]).T@np.linalg.solve(Q,signal)
        c=c.reshape(K,2)
        if share:c[:,1]=c[:,0]
        dense.append(c)
    errv=np.max(abs(v-np.stack(dense)))
    speed=resonant_speed(d,m,y,tau)
    scale=np.sqrt(tau/(K*S))
    factor=shrink(d,tau,half=False)
    expected=scale*v+factor*(speed-base[:,None,:]*scale)
    w=joint.direction(d,m,y,tau)
    errspeed=np.max(abs(w-expected[...,None]))
    yy,q,u=simulate(d,m,t,tau)
    f=fk.fields(d[:7]+(u,)+d[8:],m,0.,w,tau)
    raw,center,extra,d0,adj=_local(d[2],d[3],d[7],t,q,u,f.uhat,f.covqu,
                                   f.qdot,f.udot,m,tau)
    ref=raw+center+t*fk.covariance(f,(np.zeros_like(d0),d0),(adj,d0))+clock_stats(d,w)[0]-f.ell-extra
    errlabel=np.max(abs(l['force_clock']-ref))
    errY=np.max(abs(y-yy))
    err=dict(R=errR,frozen=errv,coeff=errspeed,label=errlabel,y=errY)
    assert max(err.values())<2.e-8,err
    return dict(m=m,K=K,shared=int(share),stress=int(stress),tau=tau,seed=seed,**err)
def main():
    rows=[test(m,k,share,s,i) for m in (1,2,3) for k in (1,4,12,64)
          for share in (True,False) for s in (False,True) for i in range(3)]
    print(len(rows),{k:max(r[k] for r in rows) for k in ['R','frozen','coeff','label','y']})
    save('counterexample_joint_check',rows)
if __name__=='__main__':main()
