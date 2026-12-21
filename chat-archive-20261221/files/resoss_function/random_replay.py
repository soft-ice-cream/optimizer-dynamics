from probe import *
RN=256
RULES=['uniform','norm','full','diag','random']
def steps(task,x,y,par,eta,ids,weights):
    U,V,vu,vv=par
    vals=[]
    for t in range(L):
        i=ids[t]
        xx=x[0,i];yy=y[0,i]
        h,z=fwd(xx,U,V)
        g,f=grad(task,xx,yy,U,V,h,z,weights if t==0 else 1.)
        vu=beta*vu-eta*g;vv=beta*vv-eta*f
        U=U+vu;V=V+vv
        z=fwd(x,U,V)[1]
        vals.append(loss(task,z,y))
    return torch.stack(vals).cpu().numpy().astype(float)
def check():
    with (P/'random_cov.csv').open(encoding='utf8')as f:items=list(csv.DictReader(f))
    start=time.perf_counter()
    for j,s in enumerate(items):
        task,r,t=[int(s[k])for k in ('task','r','t')]
        key=f'{task}_{r}_{t}.npz';eta=float(s['eta'])
        with np.load(P/('s_'+key))as a,np.load(P/('probe_'+key))as b,np.load(P/('random_'+key))as c:
            x=ten(b['x'])[None];y=ten(b['y'])[None];n=x.shape[1]
            par=[ten(a[k])[None]for k in ('U','V','vU','vV')]
            rng=np.random.default_rng(77200000+task*100000+r*1000+t)
            uu=rng.random((RN,B))
            ids=rng.integers(n,size=(L,RN,B))
            results={}
            for name in RULES:
                pr=c[name]
                cumulative=np.cumsum(pr);cumulative[-1]=1.
                ids[0]=np.searchsorted(cumulative,uu)
                w=1./(n*pr[ids[0],None])
                results[name]=steps(task,x,y,par,eta,ten(ids,torch.long),ten(w))
                assert np.isfinite(results[name]).all()
            np.savez(P/('pair_'+key),**results)
        if (j+1)%6==0:print(j+1,time.perf_counter()-start,flush=True)
if __name__=='__main__':check()
