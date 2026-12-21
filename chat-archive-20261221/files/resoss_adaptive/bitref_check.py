"""Checks for the binary sensor's classical Gaussian-site approximation."""
from common import np,record,table,ROOT
from threadpoolctl import threadpool_limits
from scipy.linalg import block_diag
import numba
import bitref as br
import bitref_cycle as bc
import node_graph as ng
from scipy.special import log_ndtr

def dense(seed=1220800000,eps=.06):
    # Build a dense independent oracle for one frozen set of Gaussian
    # sites. The physical trajectory, dynamic prior, and mean-force
    # sensitivities are generated in node-local coordinates.
    K=192;D=24
    y=np.sign(ng.singletons(1,seed,eps)['y'][0].ravel())
    z=y*y[0]
    x=np.empty((K,2));cov=np.zeros((K,3))
    br._start(z,x);init=x[0,1]
    drift=np.empty((K,5));force=np.empty((K,4))
    sites=np.zeros((K,5));ops=np.empty((K,3,3))
    adj=np.empty((K+1,3));prec=np.empty((K,3))
    for j in range(4):
        R,ir=br._radial(x[0,0],cov[0,0],j>0)
        prev=x.copy()
        br._transition(prev,eps/32.,1.23,ir,drift,force,True)
        br._sites(z,x,sites,cov,j>0,.7 if j else 1.,br._U,br._V)
        logz=br._smooth(sites,init,eps/16.,drift,x,cov,adj,ops,prec)
    m=np.empty(12,complex);u=np.empty(12,complex)
    br._out(x,cov,adj,force,R,m,u,1.,True)
    H=np.zeros((D,D))
    br._curvature(ops,force,prec,H)
    # Build a dense map from independent standard Gaussians and a
    # second map from an arbitrary rotating-frame exogenous force.
    A=np.eye(3);A[1,2]=eps/16.
    G=np.zeros((K,3,3+2*(K-1)));G[0,:,:3]=np.diag(np.sqrt([br._GV,20.,br._DV]))
    M=np.zeros((K,3));M[0]=[br._G0,init,0.]
    F=np.zeros((K,3,D))
    for k in range(K-1):
        a,b,c,r,t=drift[k]
        G[k+1]=A@G[k]
        G[k+1,:2,3+2*k:5+2*k]=np.linalg.cholesky([[c,r],[r,t]])
        M[k+1]=A@M[k]+np.array([a,b,0.])
        F[k+1]=A@F[k]
        j=2*(k//16)
        F[k+1,:2,j:j+2]+=force[k].reshape(2,2)
    G=G[:,:2].reshape(K*2,-1)
    M=M[:,:2].ravel()
    F=F[:,:2].reshape(K*2,D)
    V=G@G.T
    Q=block_diag(*[np.array([[a,b],[b,c]]) for a,b,c,_,_ in sites])
    v=sites[:,3:].ravel()
    L=np.eye(K*2)+Q@V
    r=v-Q@M
    a=np.linalg.solve(L,r)
    J=np.linalg.solve(L,Q)
    ll=v@M-.5*M@Q@M-.5*np.linalg.slogdet(L)[1]+.5*r@V@a
    mean=M+V@a
    C=V-V@J@V
    post=np.stack([np.diag(C)[::2],np.diag(C,1)[::2],np.diag(C)[1::2]],1)
    # Verify the sign and the physical units of each microstep forcing
    # against the derivative of the local log complex amplitude.
    qerr=0.
    h=eps/32
    for k in range(K-1):
        inv=ir*np.exp(np.clip(prev[0,0]-prev[k,0],-.7,1.))
        response=np.zeros((2,2))
        for j in range(2):
            angle=2*np.pi*(2*k+j)/32
            theta=angle+(prev[k,1]+prev[k+j,1])*.5
            za=np.sqrt(2.)/inv*np.exp(1j*theta)
            kick=np.sqrt(2.)*np.array([np.cos(angle),-np.sin(angle)])
            v=1j*h*np.exp(-2*br._GAM*h)*kick*(.5 if k+j==0 else 1.)
            d=1.e-3
            deriv=(np.log((za+d*v)/za)-np.log((za-d*v)/za))/(2*d)
            response+=np.stack([deriv.real,deriv.imag])
        qerr=max(qerr,float(abs(response-force[k].reshape(2,2)).max()))
    e=dict(logz=abs(logz-ll),state=abs(x.ravel()-mean).max(),cov=abs(cov-post).max(),
           force=qerr,score=abs(ng.column(u)-F.T@a).max(),
           information=abs(H-F.T@J@F).max(),min_eigen=np.linalg.eigvalsh(H).min())
    assert max(abs(v) for k,v in e.items() if k!='min_eigen')<2.e-8 and e['min_eigen']>-1.e-11,e
    return e

def checks():
    g=np.random.default_rng(1220801000)
    a=ng.singletons(128,1220801100,.06)['y']
    v=np.sign(a)
    odd=np.ones((8,12,16));odd[1,:,::2]=-1.
    odd[2:4,:,0]=-1.;odd[3:5,::2]*=-1.;odd[5:7,:,:8]=-1.
    odd[7,::2,::2]=-1.
    bits=np.concatenate((v,odd,g.choice([-1.,1.],(128,12,16))))
    z=bits.copy()
    m,u,H=br.estimate_gram(bits,.06)
    assert np.array_equal(z,bits)
    q,w,G=br.estimate_gram(-bits,.06)
    m0,u0=br.estimate(bits,.06)
    sig=g.choice([-1.,1.],len(bits))[:,None]
    mm,uu=br.estimate(bits*sig[:,:,None],.06)
    ids=g.permutation(len(bits))
    b,c=br.estimate(bits[ids],.06)
    error=dict(sign=max(abs(m+q).max(),abs(u+w).max(),abs(H-G).max()),
               flip=max(abs(mm-sig*m).max(),abs(uu-sig*u).max()),
               permute=max(abs(m[ids]-b).max(),abs(u[ids]-c).max()),
               plain=max(abs(m0-m).max(),abs(u0-u).max()),
               symmetric=abs(H-H.transpose(0,2,1)).max(),
               psd=max(0.,-float(np.linalg.eigvalsh(H).min())))
    assert max(error.values())<1.e-10,error
    for x,e in ((v[0],.06),(v+1.,.06),(v,0.),(v,-.1),(v,np.nan),(v.astype(complex),.06)):
        try:br.estimate(x,e)
        except ValueError:continue
        raise AssertionError('Rejected shape or sign expected')
    # Compare graph composition against the direct analytical products.
    n=8
    m,u,H=ng.factors(m,n),ng.factors(u,n),ng.factors(H,n)
    s,Q=ng.graph_system(m,u,H)
    t=ng.bernoulli(len(m),n,1220801200)
    i,j=ng.edge_indices(n)
    edges=t[:,i,j]
    x=ng.column(t@m)
    est=np.sum(ng.column(u)*x,axis=(1,2))
    pen=np.einsum('bni,bnij,bnj->b',x,H,x)
    error.update(score=abs((edges*s).sum(1)-est).max(),
                 gram=abs(np.einsum('bi,bij,bj->b',edges,Q,edges)-pen).max())
    assert max(error.values())<1.e-10,error
    return dict(count=len(bits),max_m=float(abs(m).max()),max_u=float(abs(u).max()),errors=error)

def trits():
    g=np.random.default_rng(1220802000)
    m=1024
    b=g.choice([-1.,1.],(m,16))
    phi=g.uniform(-np.pi,np.pi,(m,1))
    gain=np.exp(g.uniform(.35,3.25,(m,1)))
    h=gain*np.cos(phi+np.pi*np.arange(16)/8.)
    direct=log_ndtr(b*h).sum(1)
    d=.5*(b[:,:8]-b[:,8:])
    compact=((1.+d)*log_ndtr(h[:,:8])+(1.-d)*log_ndtr(-h[:,:8])).sum(1)
    vals=dict(max_log_error=abs(compact-direct).max())
    v=g.choice([-1.,1.],(128,12,16))
    v[:2]=1.
    v[1,:,::2]=-1.
    for name,fn in (('cycle',bc.estimate_gram),('fast',lambda z,e:br.estimate_fast(z,e,gram=True))):
        a,c,H=fn(v,.06)
        b,d,G=fn(-v,.06)
        vals[name+'_psd']=max(0.,-float(np.linalg.eigvalsh(H).min()))
        vals[name+'_flip']=max(abs(a+b).max(),abs(c+d).max(),abs(H-G).max())
        assert np.isfinite(a).all() and np.isfinite(c).all() and np.isfinite(H).all()
    assert max(vals.values())<1.e-9,vals
    return vals

def audit():
    from bitref_eval import CASES,case_seed,B,K,METHODS,system,metrics,auc_jack
    from scipy.stats import t
    estimates=table('bitref_evaluation');effects=table('bitref_effects')
    assert len(estimates)==45 and len(effects)==25
    errors=[];delete=[];results={}
    for i,(n,eps,lam) in enumerate(CASES):
        with np.load(ROOT/f'bitref_predictions_{i}.npz',allow_pickle=False) as z:
            labels=z['labels'].astype(float)
            values={k[5:]:z[k] for k in z.files if k.startswith('pred_')}
        raw,v=ng.draw(B,n,case_seed(i,0),eps,lam)
        assert np.array_equal(labels[:B],v)
        y=np.sign(raw[:7].reshape(-1,12,16))
        for k,fn,factor,key in METHODS:
            m,u,G=fn(y,eps)
            s,Q=system(m,u,G,n)
            h=ng.edge_posterior(s,factor*Q,lam)
            errors.append(float(abs(h-values[key][:7]).max()))
            if k+'_first' in values:
                errors.append(float(abs(lam*s-values[k+'_first'][:7]).max()))
        for key,h in values.items():
            row=next(r for r in estimates if int(r['case'])==i and r['method']==key)
            out=metrics(labels,h)
            assert all(abs(float(row[k])-value)<1.e-12 for k,value in out.items())
            auc,pseudo=auc_jack(labels,h)
            results[i,key]=auc,pseudo
            for j in (0,K//2,K-1):
                keep=(np.arange(K)!=j)
                actual=metrics(labels[keep],h[keep])['auc']
                delete.append(abs(actual-(K*auc-pseudo[j])/(K-1)))
    ps=[]
    for row in effects:
        j=int(row['case'])
        a,x=results[j,'ep_bp'];b,y=results[j,row['other']]
        assert abs(a-b-float(row['delta']))<1.e-13
        ps.append(2.*t.cdf(-abs((a-b)*np.sqrt(K)/(x-y).std(ddof=1)),K-1))
    previous=0.
    for rank,idx in enumerate(np.argsort(ps)):
        adj=max(previous,min(1.,ps[idx]*(len(ps)-rank)))
        assert abs(adj-float(effects[idx]['holm']))<1.e-11
        previous=adj
    assert max(errors)<1.e-10 and max(delete)<1.e-12
    return dict(estimates=len(errors),max_replay_error=max(errors),jackknife=len(delete),
                max_auc_error=max(delete),paired=len(effects))

def check():
    out=dict(frozen=dense(),short=dense(1220800200,.015),edge=checks(),cycle=trits())
    if (ROOT/'bitref_effects.csv').exists():out['audit']=audit()
    print(out,flush=True)
    record('bitref_check',out)

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):check()
