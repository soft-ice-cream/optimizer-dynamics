"""Post-protocol diagnostic. Exact quadratic in initial-flow scale at initialization.

Training data only. Pair adjacent independent fits in both directions, holding
the opposite design out of the population curvature calculation. The network
step in this calculation is ordinary SGD, not the multi-step AdamW experiment.
"""
from orconfirm_report import *
import torch
from torch import nn

def start(width,seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,24),nn.SiLU(),nn.Linear(24,2))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net
def features(x,norm,net):
    data=pair(x,norm)
    with torch.no_grad():
        h=net[:-1](torch.tensor(np.ascontiguousarray(data),dtype=torch.float32)).numpy().astype(float)
    minus=(h[:,0]-h[:,1])*.5
    plus=np.column_stack([.5*(h[:,0]+h[:,1]),np.ones(len(h))])
    return minus,plus
def prior(x,order):
    t,w,p=rule(order)
    prob=softmax(curve(x,AMP*t[None,:])+w,axis=1)
    mu=prob@p.T
    v=np.stack([prob@(p[i]*p[k])-mu[:,i]*mu[:,k]for i,k in ((0,0),(0,1),(1,1))])
    return mu,v
def curvature(r,v):
    a,b=r
    h11=a.T@(v[0,:,None]*a)
    h12=a.T@(v[1,:,None]*b)
    h22=b.T@(v[2,:,None]*b)
    H=np.block([[h11,h12],[h12.T,h22]])/len(a)
    assert np.linalg.eigvalsh(H).min()>-1.e-10
    return H
def expand(z,r):
    return np.column_stack([z[:,0,None]*r[0],z[:,1,None]*r[1]])
def directional_check(H,r,x):
    # Verify a double-precision Hessian-vector product with the capped readout.
    a,b=map(torch.as_tensor,r)
    t,w,p=rule(64)
    logits=torch.as_tensor(curve(x,AMP*t[None,:])+w)
    co=torch.zeros(len(H),requires_grad=True,dtype=torch.float64)
    pre=torch.stack([a@co[:24],b@co[24:]],dim=1)
    y=CAP*torch.tanh(pre/CAP)
    # Any fixed target is valid for this check, since tanh''(0)=0.
    risk=(torch.logsumexp(logits+y@torch.as_tensor(p),1)-.25*y[:,0]+.125*y[:,1]).mean()
    der=torch.autograd.grad(risk,co,create_graph=True)[0]
    v=np.cos(np.arange(len(H)))
    cur=torch.autograd.grad(der@torch.as_tensor(v),co)[0].numpy()
    return abs(cur-H@v).max()
def diagnostics(c,other):
    m,i,u=c
    d=load(cache(c))
    cfg=load(fitted(c))
    assert int(cfg['seed'])==base(c) and d['hash']==HASH
    x=pr.features(d['y'],m,DURATIONS[i])
    norm=standard(x)
    assert all(abs(norm[k]-cfg[name][k]).max()<1.e-12 for k in norm for name in ('minimum','reduced'))
    net=start(x['odd'].shape[1]+x['even'].shape[1],base(c)+3000)
    r=features(x,norm,net)
    mu=prior(x,32)[0]
    e=load(cache(other))
    y=pr.features(e['y'],m,DURATIONS[i])
    z=features(y,norm,net)
    H=curvature(z,prior(y,64)[1])
    err=directional_check(H,z,y) if u==0 else None
    if err is not None:assert err<1.e-10
    x0=mu-d['minimum']
    x1=mu-d['reduced']
    g0,g1=expand(x0,r),expand(x1,r)
    for name,t in [('minimum',x0),('reduced',x1)]:
        assert abs(np.mean(np.sum(t*t,axis=1))-cfg[name]['natural_gradient_m2'])<1.e-10
    def quad(k,f0,f1,W=None):
        diff=f1-f0
        r0=f0 if W is None else f0@W
        r1=f1 if W is None else f1@W
        inner_mean=lambda a,b:float(np.sum(a*b)/len(a))
        a=inner_mean(f0,r0)
        b=inner_mean(diff,r0)
        h=inner_mean(diff,r1-r0)
        val=inner_mean(f1,r1)
        assert abs(a+2*b+h-val)<1.e-10*(1.+abs(a))
        assert h>0 and a>0
        return dict(i=i,tau=DURATIONS[i],m=m,u=u,other=other[2],metric=k,A=a,B=b,C=h,shifted=val,
                    decrease=a-val,opt=-b/h,ratio=val/a,check=err if err is not None else '')
    return [quad('score',d['score_minimum'],d['score_reduced']),
            quad('target',d['minimum'],d['reduced']),
            quad('output_gradient',x0,x1),
            quad('param_gradient',g0,g1),
            quad('curvature',g0,g1,H)]
def report(rows):
    table=[]
    for i,tau in enumerate(DURATIONS):
        for m in (1,2,3):
            for metric in ('score','target','output_gradient','param_gradient','curvature'):
                pick=sorted([r for r in rows if r['m']==m and r['i']==i and r['metric']==metric],key=lambda x:x['u'])
                assert [r['u']for r in pick]==list(range(R))
                assert all((r['u']^1)==r['other']for r in pick)
                a,b,c,z,d=[np.array([r[k]for r in pick]).reshape(-1,2).mean(1)for k in ('A','B','C','shifted','decrease')]
                t=tests(d)
                opt=-b.mean()/c.mean()
                table.append(dict(m=m,i=i,tau=tau,metric=metric,ratio=z.mean()/a.mean(),
                       lambda_star=opt,optimal_ratio=1.-b.mean()**2/(c.mean()*a.mean()),
                       base=a.mean(),shifted=z.mean(),**t))
    assert len(table)==60
    holm(table)
    holm(table,'sign','holm_sign')
    save('orconfirm_mechanism',table)
    for k in ('score','target','output_gradient','param_gradient','curvature'):
        ix=[x for x in table if x['metric']==k]
        print(k,'ratios',min(x['ratio']for x in ix),max(x['ratio']for x in ix),
              'lambda',min(x['lambda_star']for x in ix),max(x['lambda_star']for x in ix),
              'Holm gains',sum(x['holm']<.05 and x['delta']>0 for x in ix))
    print('HVP worst error',max(x['check']for x in rows if x['check']!=''))
def run():
    check_design()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=[]
    for j,c in enumerate(DESIGN):
        m,i,u=c
        out.extend(diagnostics(c,(m,i,u^1)))
        if j%24==0:print(j,c,flush=True)
    save('orconfirm_mechanism_runs',out)
    report(out)
if __name__=='__main__':run()
