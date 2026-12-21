"""Exact tangent model at 36 saved training prefixes. Test/validation are never scored."""
from train import *
PROPOSALS=('uniform','norm','oneFull','winFull','phaseFull','finite','phase')
def build(task,x,y,U,V):
    h,_,p,d=forward(task,x,y,U,V)
    n,c=p.shape
    W=(1.-h*h)[:,None,:]*V[:-1].T[None]
    q=np.c_[h,np.ones(n)]
    J=np.concatenate(((x[:,None,:,None]*W[:,:,None,:]).reshape(n,c,-1),
             (q[:,None,:,None]*np.eye(c)[None,:,None,:]).reshape(n,c,-1)),axis=2)
    G=(d[:,None,:]@J).squeeze(1)
    if task==0:
        M=np.sqrt(p)[:,:,None]*(J-p[:,None,:]@J)
    elif task==1:M=np.sqrt(p*(1.-p))[:,:,None]*J
    else:M=J
    M=M.reshape(n*c,-1)
    return G,M,J
def probabilities(task,r,t,x,y,U,V,eta):
    n=len(x)
    G,M,J=build(task,x,y,U,V)
    H=M.T@M/n
    lam,W=np.linalg.eigh(H)
    assert lam.min()>-1.e-8
    lam=np.maximum(lam,0)
    C=G@W
    del M,H,J
    f,a,eps,ok=response(lam,eta,stats=True)
    d=np.sqrt((C*C)@(lam*f))
    dav=np.sqrt((C*C)@(lam*a))
    norm=np.linalg.norm(G,axis=1)
    unit=prob(d,0)
    def ratio(q):return ((unit-q)**2/np.maximum(q,1.e-200)).sum()
    qavg=prob(dav,0)
    chi=ratio(qavg)
    bound=(1/np.sqrt(1-.2**2)-1)/2
    assert chi<=bound+1e-7
    gr=prob(norm,0.)
    s=np.divide(d,norm,out=np.zeros_like(d),where=norm>0)
    spread=gr@((s-gr@s)**2)
    assert np.isclose(ratio(gr)*d.mean()**2,norm.mean()**2*spread,atol=1e-9,rtol=1e-7)
    seed=49721000+task*1000000+r*2000+2*10
    rng=np.random.default_rng(seed+2)
    # Use the same distribution of probes as the online algorithm, with no lookahead.
    h,z,p,dy=forward(task,x,y,U,V)
    for _ in range(t//L+1):
        A,cross,j,v=sketch(task,x,h,p,(dy@V[:-1].T)*(1.-h*h),dy,V,rng)
    l,w=np.linalg.eigh(A)
    fx,ax,_,_=response(l.clip(0),eta,stats=True)
    Q=(cross@w)**2
    probs=dict(uniform=np.ones(n)/n,norm=prob(norm),oneFull=prob(np.sqrt((C*C)@lam)),
               winFull=prob(d),phaseFull=prob(dav),finite=prob(np.sqrt(Q@fx)),phase=prob(np.sqrt(Q@ax)))
    center=(C.mean(0)**2)@(lam*f)
    coeff=.5*eta**2/B
    def raw(q):return (d**2/q).sum()/n**2
    Wgt=(C*C).sum(0)*lam*f
    item=dict(task=task,r=r,t=t,eta=eta,lmax=lam.max(),under=int(np.sum(abs(1+MOM-eta*lam)<2*np.sqrt(MOM))),
              averaged=ok.sum(),fraction=Wgt[ok].sum()/Wgt.sum(),chi_avg=chi,chi_norm=ratio(gr),
              ideal=coeff*(d.mean()**2-center),norm_ideal_extra=coeff*d.mean()**2*ratio(gr),
              avg_ideal_extra=coeff*d.mean()**2*chi,stable=int(eta*lam.max()<2*(1+MOM)))
    for k,q in probs.items():
        item[k]=coeff*(raw(q)-center)
        assert q.min()>=.25/n-1e-10 and abs(q.sum()-1)<1e-9
    assert item['winFull']>=item['ideal']-1.e-11
    return item,C,lam,W,probs
def init():
    rows=[];tic=time.perf_counter()
    for task in range(3):
        for r in range(4):
            (x,y),_,_=split(task,r)
            for t in (0,stepcount(task)//3,stepcount(task)-16):
                key=f'{task}_{r}_{t}.npz'
                with np.load(OUT/('s_'+key))as z:
                    eta=float(z['eta'])
                    info,C,lam,W,probs=probabilities(task,r,t,x,y,z['U'],z['V'],eta)
                    vel=np.r_[z['vU'].ravel(),z['vV'].ravel()]@W
                    np.savez(OUT/('probe_'+key),C=C,lam=lam,vel=vel,x=x,y=y,**probs)
                rows.append(info)
            print(task,r,round(time.perf_counter()-tic,2),flush=True)
    save('spectrum',rows)
def summarize():
    rows=load('spectrum')
    assert len(rows)==36
    for j in range(3):
        q=[a for a in rows if int(a['task'])==j]
        def col(name):return np.array([float(x[name])for x in q])
        print(DSETS[j],'unstable',sum(col('stable')==0),'avg modes',col('averaged').min(),col('averaged').max(),'fraction',col('fraction').mean(),'max chi',col('chi_avg').max())
        print('means of expected variance contribution')
        for name in (*PROPOSALS,'ideal','norm_ideal_extra','avg_ideal_extra'):
            print(name,'%.7g'%col(name).mean())
        print('relative drop vs norm(no mix)',(col('chi_norm')/(1+col('chi_norm'))).mean())
if __name__=='__main__':
    if 'show' not in sys.argv:init()
    summarize()
