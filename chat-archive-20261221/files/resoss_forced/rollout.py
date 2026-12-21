"""Actual neural networks, per-action paired paths, and a matched intervention on branch noise."""
from forecast import *
N=128
VAL=16
STEPS=32
def table(eta):
    return np.c_[eta,np.tile(RAT,2)]
def tune(eta):
    grid=table(eta)[:5]
    return np.vstack([grid,grid*[.125,1],grid*[.25,1],grid*[.5,1],grid*[2.,1],grid*[4.,1]])
def pack(u,v):return torch.cat([u.flatten(1),v.flatten(1)],1)
def neural_grad(task,x,y,u,v):
    h,z=fwd(x,u,v)
    return pack(*grad(task,x,y,u,v,h,z,1.))
def measure(task,ev,p):
    U,V=p
    return torch.stack([loss(task,fwd(x,U,V)[1],y)for x,y in ev])
def update(u,v,vel,gs,W,eta,ratio):
    k=u.shape[1]*u.shape[2]
    vel=MOM*vel-eta*(gs+(ratio-1)*(gs@W)@W.T)
    return u+vel[:,:k].reshape(-1,*u.shape[1:]),v+vel[:,k:].reshape(-1,*v.shape[1:]),vel
def predict(task,x,y,evaluations,pars,W,seq,cases,mode,chunk):
    out=[]
    for i in range(0,len(cases),chunk):
        part=cases[i:i+chunk]
        m,n=len(part),seq.shape[1]
        eta,r=ten(part).T
        a=eta.repeat_interleave(n)[:,None]
        b=r.repeat_interleave(n)[:,None]
        U,V,c,d=pars
        vel=pack(c,d)
        refU,refV,refvel=U,V,vel
        obs=[]
        for t,idx in enumerate(seq,1):
            xs=x[0,idx].repeat(m,1,1);ys=y[0,idx].repeat(m,1,1)
            if mode=='off':
                # Reference is the deterministic full-gradient trajectory of the same action.
                meanref=neural_grad(task,x,y,refU,refV)
                sel=torch.arange(m,device=DEV).repeat_interleave(n) if t>1 else torch.zeros(m*n,dtype=torch.long,device=DEV)
                same=neural_grad(task,xs,ys,refU[sel],refV[sel])
                branch=neural_grad(task,x,y,U,V)
                gs=branch+(same-meanref[sel])
                if t==1:assert torch.allclose(gs,same,rtol=1e-5,atol=1.e-7)
                refU,refV,refvel=update(refU,refV,refvel,meanref,W,eta[:,None],r[:,None])
            else:
                gs=neural_grad(task,xs,ys,U,V)
            U,V,vel=update(U,V,vel,gs,W,a,b)
            if t in (T,STEPS):
                obs.append(measure(task,evaluations,(U,V)).view(len(evaluations),m,n))
        out.append(torch.stack(obs).double().cpu().numpy())
    return np.concatenate(out,axis=2)
def run(key):
    task,r,phase=map(int,key.split('_'))
    with np.load(OUT/f'pref_{key}.npz')as d,np.load(OUT/f'pred_{key}.npz')as w:
        x,y=ten(d['x'])[None],ten(d['y'])[None]
        pars=[ten(d[tag])[None]for tag in ('U','V','a','b')]
        W=ten(w['U'])
        rng=np.random.default_rng(58109300+task*100000+r*10+phase)
        vseq=ten(rng.integers(x.shape[1],size=(T,VAL,B)),torch.long)
        grid=tune(w['eta'])
        predpick=w['pick'].copy()
        valid=predict(task,x,y,[(ten(d['xv'])[None],ten(d['yv'])[None])],pars,W,vseq,grid,'on',20)[0,0]
        val=np.where(np.isfinite(valid),valid,np.inf).mean(1)
        assert np.isfinite(val).any()
        pickv=int(np.argmin(val[:5]))
        pickwide=int(np.argmin(val))
        picks=int(np.arange(4,len(val),5)[np.argmin(val[4::5])])
        # Test paths begin only after all prediction/validation decisions have been saved.
        np.savez(OUT/f'choice_{key}.npz',valid=valid,vseq=vseq.cpu().numpy(),pickv=pickv,
                 pickwide=pickwide,picks=picks,predpick=predpick,grid=grid)
        test=[(x,y),(ten(d['xt'])[None],ten(d['yt'])[None])]
        seq=ten(rng.integers(x.shape[1],size=(STEPS,N,B)),torch.long)
        acts=np.vstack([table(w['eta']),grid[pickwide],grid[picks]])
        base=measure(task,test,pars[:2]).cpu().numpy().flatten()
        obs=predict(task,x,y,test,pars,W,seq,acts,'on',3)
        # Matched intervention for main fixed-external-step actions.
        off=predict(task,x,y,test,pars,W,seq[:T],acts[:5],'off',2)[0]
        assert np.isfinite(obs).all() and np.isfinite(off).all()
        np.savez(OUT/f'run_{key}.npz',obs=obs,off=off,base=base,actions=acts,seq=seq.cpu().numpy())
if __name__=='__main__':
    tic=time.perf_counter()
    for key in labels(*map(int,sys.argv[1:])):
        run(key)
        print(key,round(time.perf_counter()-tic,2),flush=True)
