"""Independent dense conditional density checks for endpoint proposals."""
from common import np,save
from scipy.special import logsumexp,ndtr
from scipy.linalg import block_diag
from period_core import draws,quadrature,S
from period_bounded import derivatives
from ends_geo_dev import DESIGN
from posterior_gate import AMP
import ends_geo_bound as bound
import ends_geo_bound_chart as chart
import ends_geo_bound_dual as dual
import ends_geo_bound_flow as flow
from ends_audit_direct import INNER,OUTER

def period(x,h,xi,clk,m,eps,phase,next_phase,rho,t,first):
    """Direct one-period propagation in real coordinates."""
    p=-np.sqrt(2.)*x[::2]*np.sin(x[1::2])
    q=np.sqrt(2.)*x[::2]*np.cos(x[1::2])
    dt=eps/S
    coeff=quadrature(m)
    gain=np.exp(-2.*h[2:4]*dt)
    heat=np.sqrt(h[:2]*(1.-gain**2))
    freq=np.array([1.,m])
    angles=2.*np.pi*freq/S+dt*np.array([0.,h[4]])
    speed=np.sqrt(dt)*h[5]*freq
    y=np.zeros((2,2))
    for s in range(S):
        f=np.array(derivatives(q[0],q[1],m)[:2])
        y+=coeff[:,:,s]*q[:,None]
        w=angles+speed*clk[:,s]
        p=gain*(p-t*AMP*dt*(.5 if first and not s else 1.)*f)+heat*xi[:,s]
        q,p=np.cos(w)*q+np.sin(w)*p,np.cos(w)*p-np.sin(w)*q
    v=(y[:,0]+1j*y[:,1])*np.exp(-1j*phase)
    xend=(q-1j*p)/np.sqrt(2.)
    a=np.empty(4);b=np.empty(4)
    a[::2]=v.real;a[1::2]=phase+v.imag/rho
    b[::2]=abs(xend);b[1::2]=next_phase+np.angle(xend*np.exp(-1j*next_phase))
    return a,b

def kernel(state,h,k):
    # Return raw H and B rather than H and U.
    shared=h[6]>.5
    A=np.zeros((8,(3 if shared else 4)*S))
    for l in range(2):
        for j in range(2):
            a=2*l+j
            for src in range(2):
                w=state['U'][0,k,src,:,a]
                u=(l if src==0 else (2 if shared else 2+l))*S
                scale=np.sqrt(h[l]*h[2+l])if src==0 else h[5]
                A[a,u:u+S]=w[0]*scale
                A[a+4,u:u+S]=w.sum(0)*scale
    return A

def dense(state,h,sign,x,xi,clk,rate,truncate=True):
    p=state['p'];m=state['m'];eps=state['eps'];K=p['obs'].shape[1]
    b=flow._backends(np.array([0]),h[None],p['obs'],p['r'],*state['G'],eps,np.array([sign]))
    mean,scale,mu,V=(z[0]for z in b[1:5])
    r=p['r'][0];phase=p['phase'][0];obs=p['obs'][0]
    x0=np.empty(4);x0[::2]=abs(x)
    x0[1::2]=phase[0]+np.angle(x*np.exp(-1j*phase[0]))
    u=np.linalg.solve(V[0],x0-mu[0])
    ans=.5*u@u+np.linalg.slogdet(V[0])[1]+np.log(abs(x)).sum()
    if truncate:
        for j in range(4):
            a=INNER if not j%2 else phase[0,j//2]-np.pi
            c=OUTER if not j%2 else phase[0,j//2]+np.pi
            loc=mu[0,j]+V[0,j,:j]@u[:j]
            lo=(a-loc)/V[0,j,j];hi=(c-loc)/V[0,j,j]
            if lo>0.:lo,hi=-hi,-lo
            prob=ndtr(hi)-ndtr(lo)
            if prob>1.e-120:ans+=np.log(prob)
    nb=1 if h[6]>.5 else 2
    equiv=0.
    for k in range(K):
        A=kernel(state,h,k)
        last=k+1==K
        read=x0+mean[k,0];end=read+mean[k,1]
        T=A[:4]if last else A
        R=np.diag(scale[k]**2)
        z=obs[k]-read
        if not last:
            z=np.r_[z,mu[k+1]-end]
            R=block_diag(R,V[k+1]@V[k+1].T)
        C=T@T.T+R
        eta=np.r_[xi[k].ravel(),clk[k,:nb].ravel()]
        phase_next=phase[k if last else k+1]
        def physical(v):
            w=v[2*S:].reshape(nb,S)
            if nb==1:w=np.repeat(w,2,axis=0)
            return period(x0,h,v[:2*S].reshape(2,S),w,m,eps,phase[k],phase_next,r[k],sign,k==0)
        if rate:
            def offset(v):
                base=v-A.T@np.linalg.solve(A@A.T,A@v)
                guess=base+T.T@np.linalg.solve(C,z)
                pred=np.r_[read,end]+A@guess
                y,b=physical(guess)
                return pred-np.r_[y,b]
            d=offset(eta)
            equiv=max(equiv,np.max(abs(d-offset(eta+A.T@np.arange(8)))))
            z=z+rate*d[:len(z)]
        residual=z-T@eta
        ans+=.5*(np.linalg.slogdet(R)[1]-np.linalg.slogdet(C)[1]
                 +residual@np.linalg.solve(R,residual)-z@np.linalg.solve(C,z))
        ans-=np.log(scale[k]).sum()
        x0=physical(eta)[1]
    return ans,equiv

def single(i):
    m,K,c=DESIGN[i];tau=c/K
    seed=3007500000+i
    d=draws(4,K,m,seed)
    rng=np.random.default_rng(seed+100)
    b=bound.feedback.bundle(d,m,tau,rng,details=True,cap=1.)
    y=bound.feedback.draw(b)[0]
    s=chart.prepare(y,m,tau)
    owner=np.arange(len(y))
    h=chart.static(d)
    truth=chart.planted(d,b)
    direct=chart.bridge(s,owner,rng,truth=truth)
    seq=flow.bridge(s,owner,rng,truth=truth,dynamic=False,truncate=False)
    flat_error=np.max(abs(direct['logbase']-seq['logbase']))
    xbase=b['field']['x']
    anchor=np.where(b['s'][:,None]>0.,b['xp'],b['xn'])
    base=dual.invert(anchor,h,d[7],d[8],b['s'],m,tau)
    inv=np.max(abs(xbase-base))
    truth=dict(base=xbase,slots=h,s=b['s'],xi=d[7],clk=d[8],x=anchor)
    w,r,_=dual.sample(s,owner,rng,1,truth=truth,recenter=1.)
    z=chart.planted(d,b)
    replay=bound.replay(y,m,tau,**z,details=True)
    prior=chart._prior_over_proposal(s['hist'],h[:,7:])
    terms=[];l=[]
    check=zero=identity=0.
    for sign in (-1.,1.):
        t=np.full(len(y),sign)
        off=((b['s']-sign)*AMP)[:,None,None,None]
        x=b['xp' if sign==1 else 'xn']
        xi=d[7]+off*b['heat'];clk=d[8]+off*b['clk']
        zc=dict(x=x,xi=xi,clk=clk)
        a=dual._endpoint(s,owner,h,t,rng,**zc)
        q=dual._endpoint(s,owner,h,t,rng,**zc,recenter=0.)
        zero=max(zero,np.max(abs(a['logA']-q['logA'])))
        a1=dual._endpoint(s,owner,h,t,rng,**zc,recenter=1.)
        for u,rate in ((a,0.),(a1,1.)):
            ref,err=dense(s,h[0],sign,x[0],xi[0],clk[0],rate)
            check=max(check,abs(u['logA'][0]+u['logZ'][0]-ref))
            identity=max(identity,err)
        # q in common latent coordinates; the isolated linear sensor
        # likelihood is already included in the normalized proposal density.
        j=b['jp'if sign==1 else'jn']
        x0=j+sign*replay['linear']-.5*AMP**2*replay['energy']
        terms.append(x0-a1['logA'])
        l.append(a1['logZ'])
    full=prior+replay['logdensity']+logsumexp(l,axis=0)-logsumexp(terms,axis=0)
    weight=np.max(abs(full-w))
    label=np.max(abs(r-replay['sign']))
    if max(check,identity,zero,flat_error,inv,weight,label)>1.e-6:
        raise ArithmeticError((i,check,identity,zero,flat_error,inv,weight,label))
    return dict(i=i,m=m,K=K,c=c,seed=seed,flat=flat_error,inverse=inv,dense=check,
                  recenter=identity,zero=zero,weight=weight,label=label)

def run():
    rows=[single(i)for i in range(len(DESIGN))]
    save('ends_geo_bound_flow_check',rows)
    print(*[f"{k} {max(z[k]for z in rows):.3g}"for k in list(rows[0])[5:]])
if __name__=='__main__':run()
