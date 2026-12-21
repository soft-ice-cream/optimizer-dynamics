"""Weak-clock prior correction using angular curvature times heat skewness.

The skew term is a third Hermite contraction of a centered Gaussian moment
tensor. The ramp term is a deterministic clock sensitivity of the physical
zero-noise endpoint in the moving frame. Neither term needs training draws.
"""
from common import np,save,table
from gramaudit_phase_erm import encode
from gramaudit_phase_order_trial import prepared
from gramaudit_phase_analytic import step
from gramaudit_phase_order_check import exact_angular_score
from gramaudit_phase_interpret import fisher
from phaseop import clock_std,mean_factors,columns
from coframe_system import stack,phasor,S,physical
from itertools import product
from numpy.polynomial.hermite_e import hermegauss

def ramp(meta,check=False):
    W,D,d=meta['W'],meta['D'],meta['d']
    z=meta['a']['z']
    a=meta['a']['t']
    J=np.zeros((4,4))
    J[::2,1::2]=-np.diag(d.freq)
    J[1::2,::2]=np.diag(d.freq)
    y=stack(z)[0].copy()
    q=np.zeros(4)
    N=S*d.K
    for _ in range(N):
        y,A,H,T,C=step(y,a[0],d)
        q=A@q+J@y/N
    linear=q-J@y
    v,k=mean_factors(d)
    h=columns((1j*k*v).reshape(1,d.K,S,d.m).sum(2))[0]
    bridge=D@h
    s=clock_std(d)
    if check and s>0.:
        def moved(t):
            e=np.zeros((1,d.K,2,S))
            c=np.full((1,d.K,S),t/(N*d.nu*np.sqrt(d.h)))
            p=physical(z,a,e,c,d,False)['end']
            return stack(p*phasor(-d.freq*t))[0]
        diff=lambda h:(moved(h)-moved(-h))/(2*h)
        h=.002
        error=np.max(abs((4.*diff(h)-diff(2.*h))/3.-linear))
    else:error=0.
    delta=s*(W@(linear-bridge))
    return delta,error,linear,bridge

def standard(order,p=4):
    x,w=hermegauss(order)
    idx=np.array(list(product(range(order),repeat=p)))
    return x[idx],np.prod(w[idx]/np.sqrt(2.*np.pi),axis=1)

def skewness(meta,mixed):
    G,p=standard(4)
    # Integration by parts turns the contraction into a third Hermite moment.
    r=.5*(np.einsum('iab,na,nb->ni',mixed,G,G)-np.trace(mixed,axis1=1,axis2=2))
    div=np.einsum('iib,nb->n',mixed,G)
    h=np.sum(G*r,axis=1)-div
    grad=exact_angular_score(meta,G,np.zeros(len(G)))
    return (p*h)@grad

def independent(meta,mixed):
    # Differentiate at the individual points and integrate the resulting
    # quartic directly, with an independent clock as the fifth coordinate.
    x,p=standard(3,5)
    G,W=x[:,:4],x[:,4]
    r=.5*(np.einsum('iab,na,nb->ni',mixed,G,G)-np.trace(mixed,axis1=1,axis2=2))
    diff=lambda h:p@(exact_angular_score(meta,G+h*r,W)-exact_angular_score(meta,G-h*r,W))/(2.*h)
    return (4.*diff(.025)-diff(.05))/3.

def corrected(meta,check=False):
    d=meta['d']
    b=meta['b']
    B=np.linalg.inv(np.eye(4)+np.outer(b,b))
    f=fisher(meta)
    base=meta['prior']['pd4']
    delta,err,linear,bridge=ramp(meta,check)
    cov=np.outer(b,delta)+np.outer(delta,b)
    tilt=-encode(np.zeros(4),B@cov@B)
    gauss=skewness(meta,meta['slow']['mixed'])
    micro=skewness(meta,meta['micro']['mixed'])
    if check:
        diff=max(np.max(abs(y-independent(meta,M)))for y,M in (
                (gauss,meta['slow']['mixed']),(micro,meta['micro']['mixed'])))
        assert max(diff,err)<1.e-7
    else:diff=0.
    if max(abs(gauss[:4]).max(),abs(micro[:4]).max())>1.e-11:
        raise ArithmeticError('Skewness should have zero mean-gradient effect')
    adjust=lambda g:base-np.linalg.solve(f,g)
    out=dict(pd4=base,ramp=adjust(tilt),skew=adjust(gauss),
             joint=adjust(tilt+gauss),joint_micro=adjust(tilt+micro))
    energy=lambda x:.5*x@np.linalg.solve(f,x)
    log=dict(linear=np.linalg.norm(linear),bridge=np.linalg.norm(bridge),cov=np.linalg.norm(cov),
             delta=np.linalg.norm(delta),tilt=np.linalg.norm(tilt),skew=np.linalg.norm(gauss),
             micro=np.linalg.norm(micro),predicted=energy(gauss+tilt),
             scaled_prediction=energy(gauss+tilt)/d.heat**4,
             total_micro=energy(micro+tilt),ramp_only=energy(tilt),
             skew_only=energy(gauss),ramp_check=err,skew_check=diff)
    return out,log

def check():
    rows=[]
    fits=table('gramaudit_phase_order_0')+table('gramaudit_phase_order_1')
    for K in (8,16,32,64,128,256):
        m=prepared(K,'finite')
        out,log=corrected(m,True)
        F=fisher(m)
        mean={k:''for k in out}
        if K<=128:
            a=[q for q in fits if q['K']==str(K)and q['scenario']=='finite'
               and q['method']=='micro2'and q['n']=='512']
            assert len(a)==64
            θ=np.array([[float(r['theta'+str(i)])for i in range(14)]for r in a]).mean(0)
            for k,v in out.items():
                dy=v-θ
                mean[k]=.5*dy@F@dy
        record=dict(K=K,**log,**{'pilot_'+k:z for k,z in mean.items()})
        print(record,flush=True)
        rows.append(record)
    save('gramaudit_phase_prior_check',rows)

if __name__=='__main__':check()
