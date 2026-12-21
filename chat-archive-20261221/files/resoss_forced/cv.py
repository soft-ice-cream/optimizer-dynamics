"""Live small-network gradient control; independent future batches for each prefix."""
from rollout import *
POLICIES=('plain','unit','decay','live','euclid','local','linear','energy','open','causal')
def pieces(task,x,y,U,V):
    h,z=fwd(x,U,V)
    pred=z.softmax(-1) if task==0 else z.sigmoid() if task==1 else z
    d=pred-y
    a=(d@V[:,:-1].transpose(1,2))*(1-h*h)
    g=pack(*grad(task,x,y,U,V,h,z,1.))
    return h,d,a,g
def trace_cov(first,other,norms):
    h,d,a,g=first;k,r,c,m=other
    prod=(norms*(a*c).sum(-1)+(1+(h*k).sum(-1))*(d*r).sum(-1)).mean(1)
    return prod-(g*m).sum(1)
def run_policy(key):
    task,r,phase=map(int,key.split('_'))
    with np.load(OUT/f'pref_{key}.npz')as dat,np.load(OUT/f'bell_{key}.npz')as model:
        x,y=ten(dat['x'])[None],ten(dat['y'])[None]
        params=[ten(dat[k])[None]for k in ('U','V','a','b')]
        U0,V0,pa,pb=params
        W=ten(model['U']);Eta=ten(BASE[task][phase]);ratio=ten(.2)
        rng=np.random.default_rng(81932200+task*100000+r*10+phase)
        seq=ten(rng.integers(x.shape[1],size=(T,N,B)),torch.long)
        tests=[(x,y),(ten(dat['xt'])[None],ten(dat['yt'])[None])]
        base=measure(task,tests,params[:2]).cpu().numpy().flatten()
        first=pieces(task,x,y,U0,V0)
        norms=x.square().sum(-1)
        var=trace_cov(first,first,norms)
        assert var.item()>1.e-12
        control=[]
        for idx in seq:
            xx=x[0,idx];yy=y[0,idx]
            control.append(neural_grad(task,xx,yy,U0,V0)-first[-1])
        obs=[];ktracks=[]
        for policy in POLICIES:
            U,V=U0,V0;vel=pack(pa,pb)
            K=[]
            if policy in ('euclid','local','linear','energy','causal','open'):opt=ten(model[policy])
            for t in range(T):
                if policy=='live':
                    coef=trace_cov(first,pieces(task,x,y,U,V),norms)/var
                elif policy=='open':coef=opt[t]
                elif policy=='unit':coef=ten(1.)
                elif policy=='decay':coef=ten(1.-t/(T-1))
                elif policy=='plain':coef=ten(0.)
                else:coef=1+(pack(U-U0,V-V0)@opt[t])
                coef=coef.expand(N)
                K.append(coef)
                idx=seq[t]
                gs=neural_grad(task,x[0,idx],y[0,idx],U,V)-coef[:,None]*control[t]
                U,V,vel=update(U,V,vel,gs,W,Eta,ratio)
            obs.append(measure(task,tests,(U,V)))
            ktracks.append(torch.stack(K))
        obs=torch.stack(obs).double().cpu().numpy()
        kt=torch.stack(ktracks).double().cpu().numpy()
        np.savez(OUT/f'cv_{key}.npz',base=base,obs=obs,k=kt,seq=seq.cpu().numpy(),names=POLICIES)
        if not np.isfinite(obs).all():print('nonfinite',key,flush=True)
if __name__=='__main__':
    tic=time.perf_counter()
    for key in labels(*map(int,sys.argv[1:])):
        run_policy(key)
        print(key,round(time.perf_counter()-tic,2),flush=True)
