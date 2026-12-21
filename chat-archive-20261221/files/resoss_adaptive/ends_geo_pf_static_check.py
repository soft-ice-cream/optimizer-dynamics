"""Coordinate Jacobian, inverse orbit and density tests for nuisance transport."""
from common import np,save
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from scipy.special import logsumexp
import ends_geo_pf_static as st
from ends_geo_pf_static import chart,dual
FULL=((4,.9),(7,.55),(8,.55),(0,.6),(1,.6),(2,.4),(3,.4),(5,.8))

def check_one(m,K,c,clock,seed,schedule):
    tau=c/K
    d=draws(6,K,m,seed,tau,clock)
    rng=np.random.default_rng(seed+1)
    y,M,truth,old=st.anchor(d,m,tau,rng,'prior')
    state=chart.prepare(y,m,tau)
    n=len(M);ids=np.arange(n)
    h=truth['slots']
    opts=dict(schedule=schedule,knots=9)
    plus=np.zeros(n,int)
    q,j=st.paired(state,h,ids,plus,**opts)
    back,j0=st.paired(state,q[:,1],ids,plus+1,**opts)
    static=max(np.max(abs(j-j0)),np.max(abs(q-back)))
    J=np.empty((n,9,9));delta=1.e-7
    for a in range(9):
        if a==6:
            J[:,:,a]=0.
            J[:,a,a]=1.
            continue
        v=np.zeros_like(h);v[:,a]=delta
        f=st.paired(state,h+v,ids,plus,**opts)[0][:,1]
        b=st.paired(state,h-v,ids,plus,**opts)[0][:,1]
        J[:,:,a]=(f-b)/(2.*delta)
    det=np.linalg.slogdet(J)
    jac=np.max(abs(j-det[1]))
    assert (det[0]>0.).all()
    b=st.particles(state,rng,truth=truth,count=2,pool=4,replay=True,**opts)
    s=b['s'];x=b['x'];X=b['X'];C=b['C'];ids=b['owner']
    ii=np.arange(0,len(s),2)
    t=(truth['s']>0.).astype(int)
    alt=dict(slots=s[ii,t],x=x[ii,t],s=-truth['s'],xi=X[ii,:,t],clk=C[ii,:,t])
    a=st.particles(state,rng,truth=alt,count=1,replay=True,**opts)
    inv=max(np.max(abs(a['X']-X[ii])),np.max(abs(a['C']-C[ii])),np.max(abs(a['x']-x[ii])))
    symmetry=np.max(abs(a['raw']-b['raw']))
    direct=schedule==st.DEFAULT
    err=post=0.
    if direct:
        assert np.array_equal(s[:,0,:4],s[:,1,:4])
        p=state['p']
        z0=dual._both_evidence(ids,s[:,0].copy(),p['obs'],p['r'],*state['G'],state['eps'])
        vals=[]
        for t in range(2):
            sign=np.full(len(s),1.-2.*t)
            u=s[:,t].copy()
            a=dual._endpoint(state,ids,u,sign,rng,x=x[:,t],xi=X[:,:,t],clk=C[:,:,t],recenter=(1,1.))
            d=dual.package(x[:,t],u,X[:,:,t],C[:,:,t],m)
            pred=simulate(d,m,AMP*sign,tau)[0]
            e=np.sum(abs((y[ids]-pred)/u[:,None,7:])**2,axis=(1,2))
            vals.append(a['logA']-.5*e+a['logZ']+t*b['jac'])
        vals=np.stack(vals,axis=1)
        ref=b['Z']+logsumexp(vals,axis=1)-logsumexp(z0,axis=1)
        odd=.5*(vals[:,0]-vals[:,1])
        err=np.max(abs(ref-b['logw'].ravel()))
        post=np.max(abs(np.tanh(odd)-b['signs'].ravel()))
    assert max(static,inv,symmetry,err,post)<1.e-7 and jac<5.e-5,(
        m,K,c,clock,seed,static,inv,symmetry,err,post,jac)
    return dict(m=m,K=K,c=c,clock=clock,ncoord=len(schedule),seed=seed,static=static,
                jac=jac,inverse=inv,symmetry=symmetry,direct=int(direct),density=err,sign=post)

def check():
    rows=[]
    for i,(K,c)in enumerate(((12,.03),(12,1.),(12,8.64),(48,1.))):
        for m in (1,2,3):
            for j,clock in enumerate(('independent','shared')):
                for t,schedule in enumerate((st.DEFAULT,FULL)):
                    seed=3008470000+1000*i+100*m+10*j+2*t
                    rows.append(check_one(m,K,c,clock,seed,schedule))
    save('ends_geo_pf_static_check',rows)
    print({k:max(v[k]for v in rows)for k in ('static','jac','density','sign','inverse','symmetry')})

if __name__=='__main__':check()
