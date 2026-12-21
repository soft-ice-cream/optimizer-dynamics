"""Independent algebraic checks for full-window first-score labels (CPU only).

The dense small-case solver differentiates the sensor likelihood. Its posterior
uses one 2K by 2K solve per oscillator; the production filter has no such solve.
"""
from common import np,json,record
import period_core as pc
import period_global as pg
from scipy.linalg import cho_factor,cho_solve

def dense(data,m,y,tau):
    q0,p0,F,gam,det,nu,sig,_,clock,_=data
    K=len(y);S=pc.S;L=K*S
    h=tau/L
    nodes,w=np.polynomial.hermite_e.hermegauss(5)
    w/=np.sqrt(2*np.pi)
    terms=[]
    for l in range(2):
        freq=(1,m)[l]
        g=np.exp(-2*gam[l]*h)
        b=np.sqrt(F[l]*(-np.expm1(-4*gam[l]*h)))
        angle=2*np.pi*freq/S+h*det[l]+np.sqrt(h)*nu[l]*clock[:,l,:].ravel()
        # Simulate the deterministic offset and all L impulse responses at once.
        q=np.zeros(L+1);q[0]=q0[l]
        p=np.zeros(L+1);p[0]=p0[l]
        G=np.empty((L,L+1))
        for j,(c,s) in enumerate(zip(np.cos(angle),np.sin(angle))):
            G[j]=q
            p*=g
            p[j+1]+=b
            q,p=c*q+s*p,c*p-s*q
        phase=np.exp(-2j*np.pi*freq*np.arange(S//2)/(S//2))
        Z=(np.sqrt(2.)/(S//2))*(phase@G.reshape(K,S,L+1)[:,::2])
        W=np.stack((Z.real,Z.imag),1).reshape(2*K,L+1)
        z=np.stack((y[:,l].real,y[:,l].imag),1).ravel()
        A=W[:,1:];Q=G[:,1:]
        delta=z-W[:,0]
        solve=cho_factor(A@A.T+sig[l]**2*np.eye(2*K),lower=True)
        residual=cho_solve(solve,delta)
        beta=cho_solve(solve,A)
        post=A.T@residual
        avg=G[:,0]+Q@post
        # Cov(q | Y) diagonal, no per-period boundary variables.
        B=A@Q.T
        var=np.sum(Q*Q,1)-np.sum(B*cho_solve(solve,B),0)
        if np.min(var)<-1.e-8:raise ArithmeticError('Inconsistent conditional variance')
        sd=np.sqrt(np.maximum(var,0.))
        # The conditional sensor-derivative innovation A_j^T(y-Wu)/sigma^2
        # is linear Gaussian. Integrate its product with q^r by 5-point GH.
        sensor=A.T@(delta-A@post)/sig[l]**2
        cov=-np.sum(B*beta,0)
        sd_slope=np.divide(cov,sd,out=np.zeros_like(cov),where=sd>1.e-12)
        qdraw=avg[:,None]+sd[:,None]*nodes
        zdraw=sensor[:,None]+sd_slope[:,None]*nodes
        weight=np.full(L,-h*g/b)
        weight[0]*=.5
        if l==0:
            terms.append((weight*m*((qdraw**(m-1)*zdraw)@w),(qdraw**m)@w))
        else:
            terms.append((avg,weight*sensor))
    return sum(a@b for a,b in zip(*terms))

def linear_logp(data,y,theta,tau):
    # m=1 is linear even at nonzero coupling. Use the actual physical simulator
    # as a black box on unit noise inputs and differentiate its Gaussian log law.
    K=len(y)
    n0=2*K*pc.S
    d=[np.broadcast_to(a,(n0+1,)+a.shape).copy() for a in data]
    d[7].fill(0.);d[9].fill(0.)
    d[7][1:]=np.eye(n0).reshape((n0,K,2,pc.S))
    grid=pc.physical(tuple(d),1,tau,theta)[0]
    v=np.stack((grid.real,grid.imag),-1).reshape(n0+1,-1)
    z=np.stack((y.real,y.imag),-1).ravel()
    sd=np.tile(np.repeat(data[6],2),K)
    A=v[1:]-v[0]
    V=A.T@A+np.diag(sd**2)
    u=z-v[0]
    return -.5*(u@np.linalg.solve(V,u)+np.linalg.slogdet(V)[1])

def check():
    rows=[]
    for m in (1,2,3):
        for j,(K,tau,clock) in enumerate(((1,.72,'shared'),(3,.43,'independent'),
                                          (12,.72,'mix'),(48,.72,'mix'))):
            seed=1450100000+10000*m+100*j
            d=pc.draws(3,K,m,seed,tau,clock)
            # Include low-noise and high-noise cases.
            d[6][0]=.018;d[6][1]=.16
            y,st,aux=pc.physical(d,m,tau)
            stripped=d[:7]+(None,d[8],None)
            a=pg.labels(d,m,tau)
            b=pg.from_observations(stripped,m,y,tau)
            direct=np.array([dense(tuple(x[t] for x in d),m,y[t],tau) for t in range(len(y))])
            # Also check observations NOT reconstructed from the supplied draws.
            noisy=y.copy()
            noisy[:,0,0]+=.01-.02j
            noisy[:,-1,1]+=.03j
            c=pg.from_observations(stripped,m,noisy,tau)
            truth=dense(tuple(x[0] for x in d),m,noisy[0],tau)
            err=dict(m=m,K=K,tau=tau,clock=clock,seed=seed,forward=np.max(abs(a-b)),
                     dense=np.max(abs(direct-b)),external=abs(c[0]-truth))
            if m==1 and K in (1,3,12):
                u=tuple(x[0] for x in d)
                h=.0001
                val=lambda theta:linear_logp(u,y[0],theta,tau)
                derivative=(val(-2*h)-8*val(-h)+8*val(h)-val(2*h))/(12*h)
                err['linear_deriv']=abs(derivative-a[0])
            errors=[v for k,v in err.items() if k in ('forward','dense','external')]
            if max(errors)>1.e-7 or err.get('linear_deriv',0.)>1.e-5:
                raise ArithmeticError(err)
            rows.append(err)
            print(json.dumps(err),flush=True)
    record('period_global_first_check',rows)
    print('Maximum errors', {k:max(float(row.get(k,0.)) for row in rows)
                               for k in ('forward','dense','external','linear_deriv')})

if __name__=='__main__':check()
