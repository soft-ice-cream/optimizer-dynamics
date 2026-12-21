"""Consistency of learned/analytic slots, two legacy solvers and sensitivities."""
from common import np,save
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_geo_dev import DESIGN
from ends_audit_direct import clock_rule,slots,_predict
from ends_audit_local import frame
import ends_geo_model as model
import ends_geo_slots as nodes
import ends_geo_slots_train as net
import ends_geo_slots_diff as diff
import ends_geo_slots_solver as solver
import gainlocal

def one(i,n=24,grad=True):
    m,K,c=DESIGN[i];tau=c/K
    seed=3009121000+i*100
    rng=np.random.default_rng(seed+1)
    data=draws(n,K,m,seed)
    y=simulate(data,m,AMP*np.where(rng.random(n)<.5,1.,-1.),tau)[0]
    args=frame(y,m,tau)
    v,w=clock_rule(2)
    slot=slots(args[0],args[2],args[4],m,2,3,True)
    fit=slot,np.broadcast_to(v,(n,2)).copy(),np.broadcast_to(w,(n,2)).copy()
    f=_predict(*args[:7],slot,m,tau,v,w,True,True,True,args[7])
    base=.5*(f[:,0]-f[:,1])
    ref=np.max(abs(solver.local(args,fit,m,tau)-base))
    p=model.chart(y,m,tau)
    gg=model.geometry(p,m,tau)
    direct=gainlocal.solve(p['obs'],p['r'],*gg,*fit[:1],v,w,tau,m,True,1.3,.75,True,True,1.,1.,1.)
    z=solver.solve(p,gg,*fit,tau,m)
    pair=np.max(abs(z-direct)/(1.+abs(z)))
    q=rng.permutation(n);other=y[q]*np.array([1.,-1.])
    anti=split=spread=0.
    for a,b in ((1,1),(1,2),(2,1),(2,2)):
        g=solver.predict(y,m,tau,thermal=a,clock=b)
        h=solver.predict(other,m,tau,thermal=a,clock=b)
        s=solver.equation(y,m,tau,thermal=a,clock=b)
        u=solver.equation(other,m,tau,thermal=a,clock=b)
        u[:,:,1:3]*=-1.
        anti=max(anti,np.max(abs(g[q]+h)),np.max(abs(s[q]-u)/(1.+abs(s[q]))))
        k=solver.predict(y[:5],m,tau,thermal=a,clock=b)
        split=max(split,np.max(abs(g[:5]-k)))
        spread=max(spread,np.max(abs(g-base)))
    x=net.observed(args,m)
    a=net.observed(frame(other,m,tau),m)
    feat=np.max(abs(x['features'][q]-a['features']))
    tiny=dict(i=i,m=m,K=K,c=c,n=n,seed=seed,local=ref,dual=pair,
              antisymmetry=anti,repack=split,features=feat,maxdiff=spread)
    assert max(ref,pair,anti,split,feat)<1.e-7,tiny
    for method in ('mean','precision'):
        D=data[2]*data[3];gamma=data[3];s=data[6]**2;V=data[5][:,0]**2
        raw=np.stack([D,gamma,s,np.zeros_like(s)],axis=2)[:,:,None,:]
        t=net.prepare(*args[:5],m,slot=raw,speed=V[:,None])
        target=net.targets(t,data,method=method)
        local=net.reconstruct(t,np.zeros((n,7)),method=method)
        expect=np.ones_like(target);expect[:,4:7]=0.
        ident=max(np.max(abs(target-expect)),np.max(abs(raw-local[0])),np.max(abs(local[1][:,0]-V)))
        tiny['identity_'+method]=ident
        assert ident<1.e-9
        if not grad:continue
        import torch
        pred=.2*rng.normal(size=(n,7))
        row,fixed=diff.tensors(args,x)
        v=torch.tensor(pred,dtype=torch.double,requires_grad=True)
        logits=diff.half_logit(row,fixed,v,m,tau,method)
        logits.sum().backward()
        grad0=v.grad.detach().numpy()
        forward=lambda u:solver.local(args,net.reconstruct(x,u,method=method),m,tau)
        f0=forward(pred)
        error=np.max(abs(logits.detach().numpy()-f0)/(1.+abs(f0)))
        raw=rng.normal(size=pred.shape)
        raw/=np.linalg.norm(raw,axis=1,keepdims=True)
        derivative=(grad0*raw).sum(1)
        h=1.e-6
        finite=(forward(pred+h*raw)-forward(pred-h*raw))/(2.*h)
        de=np.max(abs(finite-derivative)/(1.+abs(derivative)))
        assert error<1.e-7 and de<1.e-5,(i,method,error,de)
        tiny['logit_'+method]=error
        tiny['gradient_'+method]=de
    return tiny

def run(grad=True):
    rows=[]
    for i in range(18):
        rows.append(one(i,grad=grad))
        print('checked',i,*[float('%.2g'%v)for k,v in rows[-1].items()if k.startswith('gradient_')],flush=True)
    save('ends_geo_slots_check'if grad else'ends_geo_slots_no_grad',rows)
    print({k:max(u[k]for u in rows)for k in list(rows[0])[6:]})

if __name__=='__main__':
    from ends_geo_pf_neural import configure
    configure()
    run()
