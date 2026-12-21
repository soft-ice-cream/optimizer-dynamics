"""Zero-clock impulse response transported by the actual pre-kick clock.

The first variation matrices are computed once for each visible design.
The conditional covariance is not needed when centering unconditionally.
"""
from common import np,save,time
from coframe_system import stack,physical,draws,S,njit
from gramaudit_phase_analytic import step
from gramaudit_phase_micro import variations
from gramaudit_phase_erm import setup
from math import sin,cos,sqrt

def cached(meta):
    d=meta['d']
    x=stack(meta['a']['z'])[0]
    a=meta['a']['t'][0]
    N=d.K*S
    steps=np.empty((N,4,4))
    for j in range(N):
        x,steps[j],_,_,_=step(x,a,d)
    angle=d.freq*2.*np.pi/S+d.h*np.array([0.,d.detune])
    b=d.factors[1]/np.sqrt(2.)
    initial=np.zeros((4,4))
    # First pair of columns is for cosine, second for sine.
    initial[::2,:2]=np.diag(b*np.sin(angle))
    initial[1::2,:2]=np.diag(-b*np.cos(angle))
    initial[::2,2:]=np.diag(-b*np.cos(angle))
    initial[1::2,2:]=np.diag(-b*np.sin(angle))
    T=meta['W'].copy()
    coef=np.zeros((N,4,4))
    for j in range(N-1,-1,-1):
        coef[j]=T@initial
        T=T@steps[j]
    chi=np.exp(-2.*d.nu*d.nu*d.h*np.arange(N)[:,None]*d.freq[None,:]**2)
    prior=np.column_stack([.5*(1.+chi),.5*(1.-chi)])
    cov=np.einsum('nl,nil,njl->ij',prior,coef,coef)
    phase=meta['W']@meta['a']['phasecov'][0]@meta['W'].T
    return dict(coef=coef,cov=cov,full=cov+phase,steps=steps,initial=initial)

@njit
def _apply(coef,xi,clock,vol,m):
    n,K=xi.shape[:2]
    q=np.zeros((n,4))
    for i in range(n):
        phi=0.
        for k in range(K):
            for j in range(S):
                s=sin(phi)
                c=cos(phi)
                if m==1:
                    ss=s
                    cc=c
                elif m==2:
                    ss=2.*s*c
                    cc=c*c-s*s
                else:
                    ss=s*(3.-4.*s*s)
                    cc=c*(4.*c*c-3.)
                a=xi[i,k,0,j]
                b=xi[i,k,1,j]
                idx=k*S+j
                for l in range(4):
                    q[i,l]+=a*(c*coef[idx,l,0]+s*coef[idx,l,2])+b*(cc*coef[idx,l,1]+ss*coef[idx,l,3])
                phi+=vol*clock[i,k,j]
    return q

def apply(meta,prepared,e,c):
    d=meta['d']
    return _apply(prepared['coef'],e,c,d.nu*np.sqrt(d.h),d.m)

def check():
    rows=[]
    for K in (2,8,32,128):
        for i,scenario in enumerate(('none','finite','strong')):
            key=3187962000+10*K//2+i
            m=setup(K,scenario)
            d=m['d']
            n=32
            z=cached(m)
            e,c=draws(n,d,key)
            x=apply(m,z,e,c)
            unrot=np.zeros_like(x)
            phi=np.zeros(n)
            for j,A in enumerate(z['steps']):
                angle=phi[:,None]*d.freq
                sig=e[:,j//S,:,j%S]
                inc=np.column_stack([np.cos(angle)*sig,np.sin(angle)*sig])
                unrot=unrot@A.T+inc@z['initial'].T
                phi+=d.nu*np.sqrt(d.h)*c[:,j//S,j%S]
            err=abs(x-unrot@m['W'].T).max()
            u=variations(m,e,c)[1]@m['W'].T
            adj=abs(x-u).max()
            # A single standard normal at each marginal time has the same
            # clock law for the coefficient covariance as the complete path.
            t,w=np.polynomial.hermite_e.hermegauss(60)
            g=np.sqrt(d.h*np.arange(K*S))[:,None]*d.freq[None,:]*d.nu
            P=np.zeros((4,4))
            for a,b in zip(t,w/np.sqrt(2.*np.pi)):
                T=z['coef'][:,:,:2]*np.cos(g*a)[:,None,:]+z['coef'][:,:,2:]*np.sin(g*a)[:,None,:]
                P+=b*np.einsum('nil,njl->ij',T,T)
            cov=abs(P-z['cov']).max()
            assert max(err,cov)<1.e-10
            if scenario=='none':assert adj<1.e-10
            row=dict(K=K,scenario=scenario,seed=key,direct=err,cov=cov,micro_max=adj,
                     micro_rms=np.sqrt(np.mean((x-u)**2)))
            rows.append(row)
            print(row,flush=True)
    save('gramaudit_phase_response_check',rows)

if __name__=='__main__':check()
