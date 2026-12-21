"""Verify orthogonality, endpoint involutions, and the linear Gaussian identity."""
from common import np,save
from period_core import draws
import ends_geo_pf_smooth as sm
import ends_geo_pf_basis as bas

def trial(m,K,c,seed,clock):
    data=draws(6,K,m,seed,c/K,clock)
    rng=np.random.default_rng(seed+1)
    y,M,truth,_=sm.anchor(data,m,c/K,rng,'prior')
    state=sm.chart.prepare(y,m,c/K)
    setup=bas.statics(state,truth)
    b=sm.particles(state,rng,truth=truth,count=1,sweeps=2,replay=True)
    rows=[]
    for method in bas.METHODS:
        a=bas.one(state,truth,setup,method,replay=True,diagnostic=True)
        t=a['other']
        z=bas.one(state,t,bas.statics(state,t),method,replay=True)
        inv=max(np.max(abs(z['other'][k]-truth[k]))for k in ('slots','x','xi','clk'))
        sym=np.max(abs(a['label']-z['label']))
        orth=a['orthogonal'].max()
        dense=np.max(abs(a['label']-b['raw']))if method=='resonant'else 0.
        assert max(inv,sym,orth,dense)<1.e-7,(m,K,c,seed,method,inv,sym,orth,dense)
        rows.append(dict(m=m,K=K,c=c,seed=seed,clock=clock,method=method,
                  inverse=inv,symmetry=sym,orthogonal=orth,reference=dense,
                  overlap=a['overlap'].mean()))
    return rows

def gaussian(seed):
    rng=np.random.default_rng(seed)
    dim=24
    B=rng.normal(size=(8,dim));v=rng.normal(size=8)
    H=rng.normal(size=(8,8));S0=.05*np.eye(8)+H@H.T
    S=S0+B@B.T
    x=B.T@np.linalg.solve(S,v)
    out=[]
    for key,R in (('matched',np.linalg.qr(B.T)[0]),('one',x[:,None]/np.linalg.norm(x)),
                  ('other',np.linalg.qr(rng.normal(size=(dim,8)))[0])):
        residual=B@(np.eye(dim)-R@R.T)
        S1=S0+B@R@R.T@B.T
        q=residual.T@np.linalg.solve(S1,v)
        gap=v@np.linalg.solve(S1,v)-v@np.linalg.solve(S,v)
        ref=q@np.linalg.solve(np.eye(dim)+residual.T@np.linalg.solve(S1,residual),q)
        err=abs(gap-ref)
        if key!='other':err=max(err,abs(gap))
        assert err<1.e-8 and gap>=-1.e-10
        out.append(dict(seed=seed,method=key,gap=gap,error=err))
    return out

def check():
    rows=[];dense=[]
    for j,(K,c)in enumerate(((12,.03),(12,1.),(12,8.64),(48,1.))):
        for m in (1,2,3):
            for i,clock in enumerate(('independent','shared')):
                seed=3008671000+1000*j+100*m+10*i
                rows.extend(trial(m,K,c,seed,clock))
    for i in range(64):dense.extend(gaussian(3008676000+i))
    save('ends_geo_pf_basis_check',rows)
    save('ends_geo_pf_basis_dense',dense)
    print(max(q['error']for q in dense),
          {k:max(q[k]for q in rows)for k in ('inverse','symmetry','orthogonal','reference')})

if __name__=='__main__':check()
