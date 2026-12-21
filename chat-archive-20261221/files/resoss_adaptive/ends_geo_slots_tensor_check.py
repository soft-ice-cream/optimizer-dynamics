"""Checks for packed angular moments, local quadrature and autodiff."""
from common import np,save
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_geo_dev import DESIGN
from ends_audit_local import predict,frame
import ends_geo_slots_solver as solver
import ends_geo_slots_tensor as tensor
import ends_geo_slots_matrix as learner
import ends_geo_quadrature as quad
import ends_geo_model as model

def check_one(i,n=12,grad=True):
    m,K,c=DESIGN[i];tau=c/K
    seed=3009146000+100*i
    g=np.random.default_rng(seed+1)
    d=draws(n,K,m,seed)
    y=simulate(d,m,AMP*g.choice([-1.,1.],size=n),tau)[0]
    args=frame(y,m,tau)
    expected=predict(y,m,tau)
    vals=dict(i=i,m=m,K=K,c=c,seed=seed,n=n)
    maxerr=0.
    for weight,normalized in ((False,False),(True,False),(True,True)):
        suffix='2' if normalized else str(int(weight))
        p,ref=tensor.truth(args,m,tau,d,weight=weight)
        f=tensor.read(args,tau,p,weight=weight)[:,:2]
        single=np.max(abs(f-ref[:,None]))
        mu,r=tensor.project(args,m,tau,weight=weight)
        exact=np.max(abs(r-np.tanh(expected)))
        est=tensor.read(args,tau,mu,weight=weight)
        row=learner.setup(args,m,tau,weight=weight)
        out=.12*g.normal(size=(n,13))
        f=learner.read(row,args,out,normalized=normalized)
        direct=learner.read(row,args,np.zeros_like(out),normalized=normalized)
        init=np.max(abs(np.tanh(direct)-np.clip(row['base'],-1.+1.e-9,1.-1.e-9)))
        unit=learner.supervision(row,row['p'],normalized=normalized)
        target=np.ones_like(unit);target[:,[5,8,11,12]]=0.
        ident=np.max(abs(unit-target))
        vals.update({'single'+suffix:single,'quadrature'+suffix:exact,
                     'init'+suffix:init,'identity'+suffix:ident,
                     'projected'+suffix:np.mean((est[:,0]-r)**2),
                     'radial'+suffix:np.mean((est[:,1]-r)**2)})
        maxerr=max(maxerr,single,exact,init,ident)
        if grad:
            import torch
            z,fix=learner._physical_args(row,args)
            v=torch.tensor(out,dtype=torch.double,requires_grad=True)
            z0=learner._physical(z,fix,4.*torch.tanh(v/4.),tau,2,weight,normalized=normalized)
            z0.sum().backward()
            delta=abs(z0.detach().numpy()-f)
            err=(delta/(1.+abs(f))).max()
            noise=g.normal(size=out.shape)
            noise/=np.linalg.norm(noise,axis=1,keepdims=True)
            adj=np.sum(v.grad.detach().numpy()*noise,axis=1)
            h=1.e-6
            deriv=(learner.read(row,args,out+h*noise,normalized=normalized)-
                   learner.read(row,args,out-h*noise,normalized=normalized))/(2.*h)
            grad_err=(abs(deriv-adj)/(1.+abs(adj))).max()
            vals.update({'read'+suffix:err,'derivative'+suffix:grad_err})
            assert grad_err<1.e-5,vals
            maxerr=max(maxerr,err)
    p=model.chart(y,m,tau)
    gg=model.geometry(p,m,tau)
    q=quad.candidates(p,m,tau,prior_order=3,thermal=1,sensor=1)
    v,w=tensor.clock_rule(2)
    fit=(q,np.broadcast_to(v,(n,len(v))).copy(),np.broadcast_to(w,(n,len(w))).copy())
    a=quad.score(p,gg,q,m,tau,clock=2,detune=7)
    b=solver.nonlinear(p,gg,fit,m,tau)
    err=np.max(abs(.5*(a[:,0]-a[:,1])-b))
    vals['implicit']=err
    assert max(err,maxerr)<1.e-7,vals
    return vals

def run(grad=True):
    rows=[check_one(i,grad=grad)for i in range(18)]
    save('ends_geo_slots_tensor_check'if grad else'ends_geo_slots_tensor_plain',rows)
    print({k:max(q[k]for q in rows)for k in list(rows[0])[6:]})

if __name__=='__main__':
    import ends_geo_pf_neural as baseline
    baseline.configure()
    run()
