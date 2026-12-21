"""A third nuisance direction: the hidden, time-common detuning of oscillator 2.

The teacher path may use hidden static quantities. The student never does.
Both the derivative and the physical correction are in radians per slow time.
"""
from common import *
from period_core import TAU,S,draws,njit
from period_shift import mask
from duo_obs import basis
from duoinit_core import contract
from efficiency_audit_tail import zero_tail
from posterior_gate import AMP
import duoinit_light as lite
import duoinit_fastlaw as low
import twogain_mills as mills
import duoinit_stable as stable
import duo_moments as mom
CUT=1.3

def clock_score(data,tau,f,blind=True):
    d=zero_tail(data)if blind else data
    q,p,F,gam,det,nu,sig=d[:7]
    eps=tau/d[7].shape[1];h=eps/S
    c=f['clock_basis'];share=mask(d)
    # Heat projected detuning derivative (second mode only).
    raw=d[8][:,:,1,:].sum((1,2))*(~share)
    heat=np.sqrt(h)*(raw-c[:,:,1].sum(1))/nu[:,1]
    # Frozen angular adjoint. If a clock is common, its prior is added only once.
    x=(q-1j*p)/np.sqrt(2.)
    a=abs(x)*nu/sig
    D=F*gam/sig**2
    M=(D+a**2)[:,:,None]*np.eye(2)
    M[:,1,0]=M[:,0,1]=a.prod(1)*share
    val,U=np.linalg.eigh(M)
    z=2.*np.arcsinh(.5*np.sqrt(eps*val))[:,None,:]
    time=np.arange(c.shape[1])[None,:,None]
    taper=np.expm1((time-c.shape[1])*z)*np.expm1(-(time+c.shape[1]+1.)*z)/(1.+np.exp(-(2*c.shape[1]+1.)*z))
    r=c.copy();r[share]=r[share].sum(2,keepdims=True)
    term=(r*a[:,None,:])@U
    delta=np.sqrt(h)*np.sum((term*taper).sum(1)*U[:,1]/val,axis=1)*abs(x[:,1])/sig[:,1]
    return heat,heat+delta

def design(data,m,y,tau=TAU):
    """Third row of the static working law and the initial angular response.

    Depends on Y and static prior draws only. In particular not on det, x0 or t.
    """
    n,K=y.shape[:2];T=K-1
    F,G,nu,sig=data[2],data[3],data[5],data[6]
    pair=mask(data)
    eps=tau/K;D=F*G
    r,da,rm,fr,ft=basis(y,m,tau)
    eye=np.eye(T);off=np.eye(T,k=1)+np.eye(T,k=-1)
    W=eps*(2.*eye/3.+off/6.)
    Q=D[:,:,None,None]*W+sig[:,:,None,None]**2*(2.*eye-off)
    R=nu[:,:,None]*rm
    U=Q+R[:,:,:,None]*W*R[:,:,None,:]
    B=pair[:,None,None]*R[:,0,:,None]*W*R[:,1,None,:]
    cov=np.block([[U[:,0],B],[B.swapaxes(-1,-2),U[:,1]]])
    b=np.zeros_like(rm);b[:,1]=eps*rm[:,1]
    v=np.linalg.solve(cov,b.reshape(n,-1,1)).reshape(n,2,T)
    s=(v*rm*da).sum((1,2))
    I=(b*v).sum((1,2))
    cross=(eps*ft*v).sum(2)
    # Conditional mean response at the two initial angles.
    radius=np.maximum(.2,r[:,:,0])
    rnu=radius*nu
    C0=rnu[:,:,None]*R[:,None,:,0]*(np.eye(2)[None]+pair[:,None,None]*(1.-np.eye(2)[None]))
    C0*=eps/6.
    C0+=np.eye(2)[None]*(D*eps/6.-sig**2)[:,:,None]
    anchor=-(C0@v[:,:,0,None])[:,:,0]/radius
    anchor[:,1]+=.5*eps
    return s,I,cross,anchor
def raw(data,m,t,tau=TAU,blind=True):
    y,f=lite.labels(data,m,t,tau,mode='joint',blind=blind,details=True,include_reduced=False)
    heat,joint=clock_score(data,tau,f,blind)
    s,I,cross,anchor=design(data,m,y,tau)
    x=(data[0]-1j*data[1])/np.sqrt(2.)
    step=contract(f['initial_qp'],(1j*x*anchor)[:,:,None],np.zeros((len(t),1)))[:,0]
    est=mills.estimates(data,m,y,tau,moving=True)
    r,a,D=mills.field(x,t,est)
    L=f['joint']+contract(f['initial_qp'],r+a,D)
    # Fit coefficients for the t control conditional on observed static draws,
    # and a separate d-independent working law for the detuning correction.
    other=list(data);other[4]=np.zeros_like(data[4])
    null=mills.tilt(low.static_law(tuple(other),m,y,tau),est)
    delta=data[4][:,1]
    frozen=dict(null,s=null['s']-cross*delta[:,None])
    B,T=stable.gate(frozen,frozen['H'])
    label=mom.correct(t,L,B,4)
    return y,dict(heat=heat,joint=joint,adjusted=joint+step,init=step,t=t,d=delta,ss=s,I=I,
                   cross=cross,H=null['H'],s=null['s'],light=label,exp=T,L=L)

def reference(data,m,t,tau):
    """Independent, explicit horizontal transport along a phase perturbation."""
    from duo_check import replay
    import period_flow_kernel as pf
    import period_bounded as pb
    q,u,d=replay(data,m,t,tau)
    a=t[:,None,:,None];z=np.zeros_like(q)
    f=list(data);f[7]=u
    h=tau/(S*q.shape[1])
    shift=np.zeros_like(u)
    shift[:,:,1]=np.sqrt(h)/data[5][:,None,1,None]
    v=pf.fields(tuple(f),m,0.,shift,tau)
    adj=pb._local(data[2],data[3],data[7]*a,np.zeros(len(u)),q,u,z,z,z,z,m,tau)[-1]
    return v.ell+(adj*v.qdot+d*a*v.udot).sum((1,2,3))

def check():
    import twogain_plan as tp
    rr=[]
    for m in (1,2,3):
        for K,tau in ((6,.03),(12,.72),(48,.16)):
            seed=3390000000+m*100000+K*100
            d=draws(128,K,m,seed)
            t=np.random.default_rng(seed+200).uniform(-AMP,AMP,(128,2))
            y,g=raw(d,m,t,tau)
            ref=reference(zero_tail(d),m,t,tau)
            h=abs(g['heat']-ref)/(1.+abs(ref))
            v=mills.tilt(low.static_law(d,m,y,tau),mills.estimates(d,m,y,tau,moving=True))
            diff=g['s']-g['cross']*g['d'][:,None]-v['s']
            w=np.zeros((len(t),3,3))
            w[:,:2,:2]=g['H'];w[:,2,2]=g['I'];w[:,:2,2]=g['cross'];w[:,2,:2]=g['cross']
            errors=dict(cond=abs(diff).max(),heat=h.max(),label=0.)
            if tau==TAU:
                yy,r=tp.charges(d,m,t,'light')
                errors['label']=abs(r['label_light']-g['light']).max()
                assert abs(yy-y).max()<1.e-12
            vals=np.linalg.eigvalsh(w)
            rr.append(dict(m=m,K=K,tau=tau,**errors,small=vals.min(),largest=vals.max()))
            print(rr[-1],flush=True)
    assert max(max(x[k]for k in ('cond','heat','label'))for x in rr)<1.e-8
    assert min(x['small']for x in rr)>-1.e-9
    save('gain_detune_check',rr)
if __name__=='__main__':check()
