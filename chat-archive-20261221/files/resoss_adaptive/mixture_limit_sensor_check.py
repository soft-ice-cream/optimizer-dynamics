"""Independent full-coordinate sensor and precision checks."""
from common import *
from mixture_limit_check import dense,plain
from mixture_limit import averaged
import mixture_limit_block as blk
import mixture_limit_precision as ps
import mixture_limit_sensor as ms
from period_core import draws
from period_bounded import simulate
from scipy.special import softmax
from scipy.integrate import quad

def gamma_check():
    rows=[]
    for K in (2,3,12,48,96,192,512):
        for level in (.7,.95,1.,1.1,3.,8.,10.):
            sigma=.018*level
            b=K*sigma*sigma
            a=K-.5
            center=np.clip(np.log(a/b),np.log(ps.L),np.log(ps.H))
            fmax=a*center-b*np.exp(center)
            def integ(j):
                def f(x):return np.exp(a*x-b*np.exp(x)-fmax+j*(x-center))
                return sum(quad(f,l,r,epsabs=1.e-13,epsrel=1.e-12,limit=200)[0]
                     for l,r in [(np.log(ps.L),center),(center,np.log(ps.H))])*(np.exp(center)**j)
            for order in (1,2):
                truth=integ(order)/integ(0)
                val=ps.expected(np.array([[2*b]]),K,order)[0,0]
                error=abs(val/truth-1.)
                rows.append(dict(K=K,sigma=sigma,order=order,relative=error))
                assert error<2.e-9,rows[-1]
    save('mixture_limit_gamma_check',rows)
    print('gamma',max(a['relative'] for a in rows))

def dense_check(m,K,c,seed):
    tau=c/K
    d=draws(1,K,m,seed)
    t=np.random.default_rng(seed+1).uniform(-.8,.8,1)
    y=simulate(d,m,t,tau)[0]
    a=ms.proposal(d,y,m,t,seed+2,tau,pool=6,details=True)
    D=np.kron(np.diff(np.eye(K),axis=0),np.eye(4))
    P=np.tile(np.eye(4),(K,1))
    evidence=[];err=[]
    R=plain(averaged(a['x'],m)[0]);x=a['x'][0]
    partition,width,_=ms.partition(a['bins'].shape[-1])
    bins=a['bins'][0]
    assert np.max(abs(bins.sum(1)-1.))<1.e-12
    for j,row in enumerate(a['candidates'][0]):
        sig=a['scales'][0,j]
        V=np.tile(np.repeat(sig,2),K)
        M=dense(K,m,tau,x,row,False)
        covariance=M@M.T+np.diag(V*V)
        W=np.linalg.inv(covariance)
        J=P.T@W@P
        C=W-W@P@np.linalg.solve(J,P.T@W)
        speed=np.array([1.,m])*row[5]
        F=x*(-row[2:4]-.5*speed**2+1j*np.array([0.,row[4]]))
        mu=tau/K*np.kron(np.arange(K)+.5,plain(F)+t[0]*R)
        v=plain(y[0])-mu
        # Normalization of the full 4K-dimensional density followed by
        # integration over four flat initial coordinates, including sigmas.
        log0=-.5*(np.linalg.slogdet(covariance)[1]+np.linalg.slogdet(J)[1]+v@C@v)
        pit=np.searchsorted(partition,sig,side='right').clip(1,len(partition)-1)-1
        ratio=np.log(width[pit]/(bins[np.arange(2),pit]*(ms.HI-ms.LO))).sum()
        evidence.append(log0+ratio)
        err.append([abs(log0-a['values'][0,j,0]),abs(ratio-a['prior_adjustment'][0,j])])
    prob=np.max(abs(softmax(evidence)-a['weights'][0]))
    idx=int(a['idx'][0])
    row=a['candidates'][0,idx]
    sig=a['scales'][0,idx][None,:]
    Dnew=(np.sqrt(2.)*a['xp'].real,-np.sqrt(2.)*a['xp'].imag,
          row[None,:2],row[None,2:4],np.array([[0.,row[4]]]),
          row[5]*np.array([[1.,m]]),sig,a['proposed_xi'],a['proposed_clock'],np.zeros_like(d[9]))
    yp=simulate(Dnew,m,t,tau)[0]
    v=y-a['xp'][:,None,:]-a['projected_proposed']
    logq=-.5*np.linalg.norm(v/sig[:,None,:])**2-2*K*np.log(sig).sum()
    logp=-.5*np.linalg.norm((y-yp)/sig[:,None,:])**2-2*K*np.log(sig).sum()
    balance=abs(logp-logq-a['proposed_log_ratio'][0])
    # Precision susceptibility via finite perturbations of inverse covariance.
    h=ps.correction(d,y,m,t,tau,visible=True,details=True)
    def test(new):
        f=ps.solve_modes(h['probe'],h['weight'],h['radii'],1./np.sqrt(new),h['aux'],h['unit'])
        return np.sum((h['response'].conj()*f).real)
    differences=[]
    for i in range(2):
        e=h['precision']*np.eye(2)[i][None,:]*1.e-4
        der=(8*(test(h['precision']+e)-test(h['precision']-e))-(test(h['precision']+2*e)-test(h['precision']-2*e)))/(12*e[0,i])
        differences.append(abs(der-h['derivative'][0,i]))
    # All parameters of the sensor correction other than actual precision
    # must be invariant when we alter sigma and undo the innovation change.
    g=ps.estimate(d,y,m,t,tau,details=True)
    nd=tuple(v.copy()for v in d)
    nd[6][:]=np.array([.101,.082])
    nd[9][:]*=(d[6]/nd[6])[:,None,:,None]
    g2=ps.estimate(nd,y,m,t,tau,details=True)
    scale=max(abs(g['derivative']-g2['derivative']).max(),np.max(abs(g['precision']/g2['precision']-1.)))
    out=dict(K=K,c=c,m=m,seed=seed,log=max(v[0]for v in err),prior=max(v[1]for v in err),
             weights=prob,balance=balance,precision=max(differences),fixed=scale)
    assert max(list(out.values())[4:])<2.e-7,out
    return out
def run():
    gamma_check()
    rows=[]
    for m in (1,2,3):
        for K in (2,4,12):
            for c in (.0003,.01,.36,8.64):
                rows.append(dense_check(m,K,c,1975500000+100*len(rows)))
    save('mixture_limit_sensor_check',rows)
    print({k:max(v[k]for v in rows)for k in list(rows[0])[4:]})
if __name__=='__main__':run()
