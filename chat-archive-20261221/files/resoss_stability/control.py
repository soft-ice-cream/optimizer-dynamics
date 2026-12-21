"""Frozen projection intervention on a real nonlinear network. Validation before test."""
from boundary import *
from probe import ten,grad,fwd,loss
METHODS=('shared','curv','energy','modal','joint','random','gain')
STEP=2.**np.arange(-10,2.01,.5)
def configs():
    # (method, effective scale, momentum out, momentum in, gradient multiplier out/in)
    grid=[]
    for name in METHODS:
        for alpha in STEP:
            if name=='shared':
                grid.extend((name,alpha,b,b,1-b,1-b)for b in (0.,.5,.9,.98))
            elif name=='gain':
                grid.extend((name,alpha,.5,.5,c,d)for c,d in ((.5,.1),(.1,.5)))
            else:
                grid.extend((name,alpha,b,c,1-b,1-c)for b,c in ((.5,.9),(.9,.5)))
    return grid
def pack(a,b):
    return torch.cat((a.flatten(1),b.flatten(1)),1)
def move(v,g,p,alpha,b,c,u,w):
    # Matrices p shaped (actions, parameters, k), v,g shaped (actions, draws, parameters).
    t=b*v-alpha*u*g
    delta=(c-b)*v-alpha*(w-u)*g
    return t+(delta@p)@p.transpose(1,2)
def evaluate(task,pars,x,y,xe,ye,proj,idx,choices,chunk=40):
    obs=[]
    for i in range(0,len(choices),chunk):
        actions=choices[i:i+chunk]
        m,n=len(actions),idx.shape[1]
        p=torch.stack([proj[k[0]]for k in actions])
        coef=[ten(np.asarray(a))[:,None,None]for a in list(zip(*actions))[1:]]
        U,V,a,b=pars
        cut=U.numel()
        v=pack(a,b)[None].expand(m,n,-1)
        for j in idx:
            X=x[j].repeat(m,1,1);Y=y[j].repeat(m,1,1)
            h,z=fwd(X,U,V)
            gu,gv=grad(task,X,Y,U,V,h,z,1.)
            g=pack(gu,gv).view(m,n,-1)
            v=move(v,g,p,*coef)
            U=U+v[:,:,:cut].reshape(-1,*U.shape[1:])
            V=V+v[:,:,cut:].reshape(-1,*V.shape[1:])
        scores=loss(task,fwd(xe,U,V)[1],ye)
        obs.append(scores.view(m,n).double().cpu().numpy())
    return np.concatenate(obs)
def run(key):
    with np.load(OUT/f'pref_{key}.npz')as data,np.load(OUT/f'proj_{key}.npz')as basis:
        task,r,phase=map(int,key.split('_'))
        rng=np.random.default_rng(7361200+10000*task+r*7+phase)
        x,y=ten(data['x']),ten(data['y'])
        proj={k:ten(basis[k])for k in METHODS if k not in ('shared','gain')}
        proj.update(gain=proj['joint'],shared=proj['joint'])
        pars=[ten(data[k])[None]for k in ('U','V','a','b')]
        cand=configs()
        seq=ten(rng.integers(len(x),size=(32,16,B)),torch.long)
        valid=evaluate(task,pars,x,y,ten(data['xv'])[None],ten(data['yv'])[None],proj,seq,cand)
        val=np.where(np.isfinite(valid),valid,np.inf).mean(1)
        pick=[]
        for name in METHODS:
            subset=np.array([i for i,q in enumerate(cand)if q[0]==name])
            pick.append(subset[val[subset].argmin()])
        assert np.isfinite(val[pick]).all()
        selected=[cand[i]for i in pick]
        # Independent future batches, test samples first evaluated here.
        testseq=ten(rng.integers(len(x),size=(32,64,B)),torch.long)
        xt,yt=ten(data['xt'])[None],ten(data['yt'])[None]
        test=evaluate(task,pars,x,y,xt,yt,proj,testseq,selected)
        base=loss(task,fwd(xt,*pars[:2])[1],yt).item()
        assert np.isfinite(test).all()
        rows=[]
        for i,case,vec in zip(pick,selected,test):
            name,alpha,b,c,u,w=case
            rows.append(dict(task=task,r=r,phase=phase,method=name,alpha=alpha,bout=b,bin=c,go=u,gi=w,
                         val=val[i],test=vec.mean(),base=base,se=vec.std(ddof=1)/8,
                         overlap=float((proj[name].T@proj['curv']).square().sum())/4,
                         res=float(basis['res'])))
        np.savez(OUT/f'paths_{key}.npz',valid=valid,test=test,pick=pick,seq=seq.cpu().numpy(),testseq=testseq.cpu().numpy())
        save(OUT/f'ctrl_{key}.csv',rows)
def main(begin,end):
    start=time.perf_counter()
    for r in range(begin,end):
        for task in range(3):
            for phase in (0,1):
                key=f'{task}_{r}_{phase}'
                run(key)
                print(key,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
