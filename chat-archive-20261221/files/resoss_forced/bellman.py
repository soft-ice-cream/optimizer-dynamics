"""Finite-horizon scalar snapshot control. Compute policies on training data only."""
from forecast import *
def optimize(z,D,T):
    l=z.l;d=z.cast(D);u=z.u; b=MOM; a=1+b-d*l
    pos,delta=z.mean_path(d,T)
    out={}
    def regress(weight):
        y=u@weight if weight.ndim==2 else u*weight
        # d_cross = E Delta_i M u_i / b. The average of y vanishes in exact arithmetic.
        v=(z.q@y.unsqueeze(-1)).flatten()
        dc=(z.flat.T@v/z.n-l*y.mean(0))/z.b
        coeff=(u*y).sum()/(z.b*z.n)
        assert coeff>0
        return coeff,dc
    for name,M in [('euclid',torch.ones_like(d)),('local',.5*l*d.square())]:
        c,dc=regress(M);out[name]=(dc/c).expand(T,-1)
    # No random curvature in the future propagation. Use the same state right before the batch.
    r=torch.ones_like(d);prev=r*0;feedback=[]
    for _ in reversed(range(T)):
        c,dc=regress(.5*l*(d*r).square());feedback.append(dc/c)
        prev,r=r,a*r-b*prev
    out['linear']=torch.stack(feedback[::-1])
    # Diagonal value approximation. Project the Schur complement onto diagonal coordinates.
    xd=.5*l;yd=xd*0;zd=xd*0;feedback=[]
    for _ in reversed(range(T)):
        M=xd*d.square()
        c,dc=regress(M);feedback.append(dc/c)
        xd,yd,zd=a.square()*xd+2*a*yd+zd+z.V@M-dc.square()/c,-b*(a*xd+yd),b*b*xd
    out['energy']=torch.stack(feedback[::-1])
    det=((z.g+.5*l*pos[-1])*pos[-1]).sum()
    out['det']=det
    for kind in ('open','causal'):
        X=torch.diag(.5*l);Y=X*0;Z=X*0
        feedback=[];weights=[];coef=[];val=det.clone();unit=det.clone()
        for t in reversed(range(T)):
            M=d[:,None]*X*d
            c,dc=regress(M)
            k=1+dc@pos[t]/c
            feedback.append(dc/c);weights.append(c);coef.append(k)
            cost=((delta[t]@M)*delta[t]).sum()/(z.n*z.b)
            unit+=cost
            val+=cost-c*(k-1).square()
            if t==0:break
            N=z.noise(M)
            if kind=='causal':
                N-=torch.outer(dc,dc)/c
            aux=a[:,None]*X+Y.T
            X,Y,Z=aux*a+a[:,None]*Y+Z+N,-b*aux,b*b*X
            X=(X+X.T)*.5
        if kind=='open':
            out['open']=torch.stack(coef[::-1])
            out['weight']=torch.stack(weights[::-1])
            out['unit_value']=unit
        else:
            out['causal']=torch.stack(feedback[::-1])
            out['bellweight']=torch.stack(weights[::-1])
        out[kind+'_value']=val
    return {k:m.double().cpu().numpy()for k,m in out.items()}
def fit(key):
    task,r,phase=map(int,key.split('_'))
    with np.load(OUT/f'pref_{key}.npz')as data:
        l,q,h,v,W=base_features(data)
    D=np.full_like(l,BASE[task][phase]);D[-4:]*=.2
    z=Problem(l,q,h,v,torch.float32 if task==0 else torch.float64)
    out=optimize(z,D,T)
    out.pop('bellweight')  # needed only by the explicit regret calculation in value.py
    for name in ('euclid','local','linear','energy','causal'):
        out[name]=out[name]@W.T
    for k in out:assert np.isfinite(out[k]).all()
    assert out['det']<=out['causal_value']+1e-5 and out['causal_value']<=out['open_value']+1e-5
    assert out['open_value']<=out['unit_value']+1e-5
    np.savez(OUT/f'bell_{key}.npz',U=W[:,-4:],**out)
if __name__=='__main__':
    tic=time.perf_counter()
    for k in labels(*map(int,sys.argv[1:])):
        fit(k)
        print(k,round(time.perf_counter()-tic,2),flush=True)
