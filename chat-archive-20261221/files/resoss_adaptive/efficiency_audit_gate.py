"""Independent weak-label audit using direct moments rather than integration by parts."""
from common import ROOT,np,sys,save
from scipy.special import roots_legendre,eval_legendre,softmax
from functools import lru_cache

A=.8
@lru_cache(None)
def quadrature(order):
    t,w=roots_legendre(order)
    j=np.arange(1,7)
    p=eval_legendre(j[None,:],t[:,None])
    # Q_j(t) = integral_t^1 P_j(x)dx, evaluated by antiderivatives.
    q=(eval_legendre((j-1)[None,:],t[:,None])-eval_legendre((j+1)[None,:],t[:,None]))/(2.*j+1.)
    return t,w,p,q

def objective(h,k,e,order=96):
    """Working score E[L|t]=h-A k t, Var(L|t)=e-k.
    Compute the exact covariance normal equations by direct product integration.
    """
    t,w,p,q=quadrature(order)
    mean=h[:,None]-A*k[:,None]*t
    weights=softmax(np.log(w)+A*t*(mean+.5*A*k[:,None]*t),axis=1)
    ctr=A*mean[...,None]*q-p
    wr=weights[...,None]*ctr
    S=np.swapaxes(ctr,1,2)@wr+(A*A*(e-k))[:,None,None]*(q.T@(weights[...,None]*q))
    R=-p.T@wr
    assert np.min(e-k)>=0.
    B=np.linalg.solve(S,R.transpose(0,2,1)).transpose(0,2,1)
    return B,np.max(abs(wr.sum(axis=1)),1),np.linalg.cond(S),S,R

def load(m,u):
    path=ROOT/'efficiency_cache'/f'trial_{m}_{u}.npz'
    fields=('dh','dj','energy','theta','jac','label_local','force_clock')
    if path.exists() and '--regenerate' not in sys.argv:
        with np.load(path,allow_pickle=False) as f:
            return {k:f['train__'+k][:2048] for k in fields}
    if '--regenerate' in sys.argv:
        from efficiency_data import build
        source=1770000000+m*2500000+u*70000
        return build(2048,m,source,'extra')
    raise FileNotFoundError('Cached training data missing. Use --regenerate.')

def run():
    from rbteacher import conditional_gate
    rows=[]
    for m in (1,2,3):
        for u in range(24):
            d=load(m,u)
            law=np.column_stack([d['dh'],-d['dj'],np.zeros(2048)])
            h,k=d['dh'],d['dj']
            e=np.maximum(d['energy'],k)
            t=d['theta']/A
            j=np.arange(1,7)
            p=eval_legendre(j[None,:],t[:,None])
            q=(eval_legendre((j-1)[None,:],t[:,None])-eval_legendre((j+1)[None,:],t[:,None]))/(2.*j+1.)
            ctr=q*(A*d['force_clock']/d['jac'])[:,None]-p
            b=conditional_gate(law,e)
            official=p+(b@ctr[...,None])[...,0]
            recovered=np.max(abs(official-d['label_local']),axis=1)
            B,z,cond,V,D=objective(h,k,e)
            ideal=p+(B@ctr[...,None])[...,0]
            diff=np.max(abs(ideal-d['label_local'])[:,:2],1)
            gap=b-B
            inflation=((gap@V)*gap).sum(axis=(1,2))
            row=dict(m=m,u=u,n=len(h),max_h=abs(h).max(),max_k=k.max(),
                     prob_zero_variance=np.mean(k>=d['energy']),normal_equations=np.max(abs(B@V-D)),
                     condition=np.max(cond),mean_zero=z.max(),gate_change=np.max(abs(gap)),
                     identical=recovered.max(),train_max=diff.max(),train_rms=(np.mean(diff**2))**.5,
                     above_1em8=int(np.sum(diff>1.e-8)),above_1em5=int(np.sum(diff>1.e-5)),
                     excess_working_energy=inflation.max(),frac32=(ideal[:,:2].astype('f4')!=d['label_local'][:,:2].astype('f4')).mean())
            rows.append(row)
        print(m,'done',flush=True)
    assert len(rows)==72
    save('efficiency_audit_gate',rows)
    print({k:max(r[k]for r in rows) for k in rows[0]},flush=True)
    assert max(r['identical']for r in rows)<1.e-8

if __name__=='__main__':
    run()
