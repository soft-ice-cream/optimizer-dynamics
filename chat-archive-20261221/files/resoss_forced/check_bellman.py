"""Exact enumeration with causal and precomputed strategies plus perturbation checks."""
from bellman import *
from itertools import product
def check():
    rng=np.random.default_rng(937704)
    errors=[];regrets=[]
    for rep in range(10):
        q=rng.normal(size=(3,2,5))*.6
        _,U=np.linalg.eigh((q.transpose(0,2,1)@q).mean(0))
        q=q@U
        H=q.transpose(0,2,1)@q
        l=np.diag(H.mean(0)).copy()
        v=rng.normal(size=5)*.25;h=rng.normal(size=(3,5))+.7*H[:,:,1]
        d=rng.uniform(.02,.4,size=5)
        model=Problem(l,q,h,v,torch.float64,'cpu',b=2)
        ix=np.array(list(product(range(3),repeat=2)))
        hb=h[ix].mean(1);HH=H[ix].mean(1);ctrl=hb-h.mean(0)
        for tmax in (1,2,3,4):
            plan=optimize(model,d,tmax)
            def objective(name,shift=None):
                x=np.zeros((1,len(v)));s=v[None,:]
                for j in range(tmax):
                    k=np.ones(len(x))
                    if name=='causal':k+=x@plan['causal'][j]
                    if name=='open':k[:]=plan['open'][j]
                    if shift is not None:k+=shift[j]
                    g=hb[:,None,:]+np.einsum('nij,kj->nki',HH,x)-ctrl[:,None,:]*k[None,:,None]
                    ds=MOM*s[None]-g*d
                    x=(x[None]+ds).reshape(-1,len(v));s=ds.reshape(x.shape)
                return np.mean(x@h.mean(0)+.5*((x@H.mean(0))*x).sum(1))
            for p in ('open','causal','unit'):
                best=objective(p)
                errors.append(abs(plan[p+'_value']-best))
                if p=='unit':continue
                shift=rng.normal(size=tmax)*.4
                regret=objective(p,shift)-best
                if p=='open':errors.append(abs(regret-np.sum(shift**2*plan['weight'])))
                regrets.append(regret)
            assert plan['causal_value']<=plan['open_value']+1e-11
    print('checks',len(errors),'max error',max(errors),'min perturbed regret',min(regrets))
    assert max(errors)<1e-10 and min(regrets)>-1e-11
if __name__=='__main__':check()
