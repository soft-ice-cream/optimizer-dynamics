"""Candidate selection uses shuffled training data only. Modal labels are for reporting."""
from system6 import *
I,J=np.where(~np.eye(6,dtype=bool))
FLOW=(np.eye(6)[J]-2*np.eye(6)[I])/np.sqrt(5.)
def pairs(z):
    u=z[:,I].conj()**2*z[:,J]
    return np.stack((u.real,u.imag),axis=2)
def standard(x,n):
    return (x-x[:n].mean(0))/np.maximum(x[:n].std(0),1.e-8)
def remove(x,y,n):
    # Residualization of y with respect to an affine model of x.
    v=np.column_stack((x,np.ones(len(x))))
    return y-v@np.linalg.lstsq(v[:n],y[:n],rcond=None)[0]
def ridge(x,t,n,lamb):
    xc=x[:n].mean(0);xs=np.maximum(1.e-9,x[:n].std(0));z=(x-xc)/xs
    tc=t[:n].mean(0)
    a=z[:n]
    grams=a.T@a
    return z@np.linalg.solve(grams+lamb*n*np.eye(grams.shape[0]),a.T@(t[:n]-tc))+tc
def fit_y(x,y,n):
    # Same conditional mean readout for all encoders. No test samples in selection.
    k=n*3//4
    grid=(.0001,.001,.01,.1,1.,10.)
    scores=[np.mean((ridge(x[:n],y,k,b)[k:n]-y[k:n])**2)for b in grid]
    return ridge(x,y,n,grid[int(np.argmin(scores))])
def representation(u0,u,y,n):
    a=energy(u)
    h=pairs(u)
    seq=pairs(u0[:n])
    corr=np.sum(h[:n]*seq,axis=2)/(np.linalg.norm(h[:n],axis=2)*np.linalg.norm(seq,axis=2)+1.e-15)
    slow=int(np.argmax(corr.mean(0)))
    X=h.reshape(len(u),-1)
    free=remove(a,X,n)
    G=free[:n].reshape(n,30,2)
    T=remove(a[:n],y[:n],n)
    XX=np.einsum('ijk,ijl->jkl',G,G)
    XY=np.einsum('ijk,il->jkl',G,T)
    beta=np.linalg.solve(XX+1.e-10*np.eye(2),XY)
    score=np.sum(XY*beta,axis=(1,2))
    phys=np.sum(np.einsum('ikl,il->ik',XY,FLOW)*np.einsum('ikl,il->ik',beta,FLOW),axis=1)
    assert np.min(phys)>=-1.e-9 and np.max(phys-score)<1.e-7
    best,second=np.argsort(-phys)[:2]
    any_pair=int(score.argmax())
    def choose(j):return np.column_stack((a,h[:,j]))
    xc=X-X[:n].mean(0)
    pc=np.linalg.eigh(xc[:n].T@xc[:n])[1][:,-2:]
    # Estimate the top two directions of predicted residual action change.
    pred=fit_y(free,T,n)
    L=np.linalg.svd(pred[:n],full_matrices=False)[2].T[:,:2]
    past=a-energy(u0)
    z=dict(actions=a,history=np.c_[a,past],raw=np.c_[a,u.real,u.imag],
           flow=choose(best),generic=choose(any_pair),slow=choose(slow),
           pca=np.c_[a,xc@pc],rrr=np.c_[a,pred@L],full=np.c_[a,X],
           flow2=np.c_[a,h[:,best],h[:,second]],flowhist=np.c_[a,h[:,best],past])
    return z,dict(flow=int(best),second=int(second),generic=any_pair,slow=slow)
def batch(case,r):
    with np.load(path(case,r))as b:
        assert int(b['seed'])==seed(case,r)
        z=b['z'];perm=b['perm'];peak=b['peaks']
    assert np.array_equal(np.sort(perm),np.arange(6))
    return z,perm,peak
def dataset(z,n,lag):
    idx=np.r_[np.arange(n),np.arange(1024,2048)]
    t0,u=z[0,idx],z[1,idx]
    y=energy(z[2 if lag==1 else 3,idx])-energy(u)
    return t0,u,y
def predict(x,y,n):
    return fit_y(x,y[:n],n)[n:]
def run_case(case,r,n,lag):
    z,perm,peak=batch(case,r)
    t0,u,y=dataset(z,n,lag)
    inputs,ids=representation(t0,u,y[:n],n)
    input_ids={k:f'{perm[I[v]]}-{perm[J[v]]}'for k,v in ids.items()}
    def oracle(j):
        return pairs(u)[:,np.flatnonzero((perm[I]==0)&(perm[J]==j))[0]]
    inputs.update(known=np.c_[energy(u),oracle(1)],wrong=np.c_[energy(u),oracle(5)],
                  known2=np.c_[energy(u),oracle(1),oracle(5)])
    rows=[];target=(y>0).astype(float)
    tag=dict(case=case,r=r,n=n,lag=lag)
    for name,x in inputs.items():
        yhat=predict(x,y,n)
        phat=np.clip(predict(x,target,n),0.,1.)
        err=(yhat-y[n:])**2
        assert np.isfinite(err).all() and err.shape==(1024,6)
        rows.append(dict(**tag,name=name,width=x.shape[1],mse=err.mean(),
                         brier=np.mean((phat-target[n:])**2),source=err[:,perm==0].mean()))
    return rows,dict(**tag,**input_ids,sat=np.mean(peak.max(0)>4.),largest=peak.max())
def run(w,njobs):
    t=time.perf_counter();rows=[];sel=[]
    for r in range(w,R,njobs):
        for case in CASES:
            for n in (64,1024):
                for lag in (1,3):
                    out,choices=run_case(case,r,n,lag)
                    rows+=out;sel.append(choices)
        print(r,round(time.perf_counter()-t,1),flush=True)
    put('runs_part'+str(w),rows);put('choices_part'+str(w),sel)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
