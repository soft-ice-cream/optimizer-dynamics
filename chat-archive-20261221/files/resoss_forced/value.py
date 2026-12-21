"""Exact in-model regret for a fixed causal controller, without subtracting close losses."""
from bellman import *
def evaluate(z,D,p,pstar,aweight):
    d=z.cast(D); T0=len(aweight)
    pos,_=z.mean_path(d,T0)
    a=1+MOM-d*z.l
    X=z.l.new_zeros(z.p,z.p);Y=X.clone();Z=X.clone()
    terms=[]
    for t in range(T0):
        E=X+torch.outer(pos[t],pos[t])
        dp=z.cast(p[t]-pstar[t])
        terms.append(aweight[t]*(dp@(E@dp)))
        if t==T0-1:break
        # Noise covariance of (Delta - u p^T)x for the given causal rule.
        wt=z.cast(p[t]);cross=E@wt
        block=(z.flat@cross).view(z.n,z.c,1)
        delta=(z.q.transpose(1,2)@block).squeeze(-1)-z.l*cross
        M=z.noise(E)+(z.u.T@((wt@cross)*z.u-delta)-delta.T@z.u)/(z.n*z.b)
        R=a[:,None]*Y
        X,Y,Z=a[:,None]*X*a-MOM*(R+R.T)+MOM*MOM*Z+d[:,None]*M*d,a[:,None]*X-MOM*Y.T,X
        X=.5*(X+X.T)
    return torch.stack(terms).double().sum().item()
def run(k):
    task,r,phase=map(int,k.split('_'))
    with np.load(OUT/f'pref_{k}.npz')as data:
        l,q,h,v,W=base_features(data)
    D=np.full_like(l,BASE[task][phase]);D[-4:]*=.2
    z=Problem(l,q,h,v,torch.float32 if task==0 else torch.float64)
    plan=optimize(z,D,T)
    with np.load(OUT/f'cv_{k}.npz')as e:
        base=float(e['base'][0])
    with np.load(OUT/f'bell_{k}.npz')as s:
        assert np.allclose(s['causal'],plan['causal']@W.T,rtol=1e-4,atol=2e-6)
    res=dict(task=task,r=r,phase=phase,base=base)
    for policy in ('euclid','local','energy','linear','unit'):
        p=np.zeros_like(plan['causal'])if policy=='unit' else plan[policy]
        cost=evaluate(z,D,p,plan['causal'],plan['bellweight'])
        assert cost>=-1e-10,(k,policy,cost)
        res[policy]=cost/base
    direct=float(plan['unit_value']-plan['causal_value'])
    res['abscheck']=abs(res['unit']*base-direct)
    assert res['abscheck']<1e-5
    return res
if __name__=='__main__':
    rows=[];start=time.perf_counter()
    for key in labels(320,336):
        rows.append(run(key))
        if len(rows)%6==0:
            save(OUT/'regret.csv',rows)
            print(len(rows),round(time.perf_counter()-start,2),flush=True)
