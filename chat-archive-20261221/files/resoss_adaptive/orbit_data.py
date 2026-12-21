"""Training labels and deployment-only selection data for angular experiments."""
from orbit_probe import *
from phasepilot_data import valseed
from phasepilot import score_label
def orbitfile(k,r):return ROOT/'orbit_cache'/f'pilot_{k}_{r}.npz'
def netfile(k,r,n):return ROOT/'orbit_cache'/f'weight_{k}_{r}_{n}.npz'
def samples(d,s,n=8192,order=4,modes=METHODS):
    z,t=conditions(n,s);q=[]
    for j in range(0,n,1024):
        i=slice(j,j+1024)
        g,a=input_data(z[i],t[i],d)
        q.append(sample_h(g,a,z[i],t[i],s+1+100*(j//1024),d,order,modes))
    return join(q)
def validation(b,d,keep=128,size=None,radius=8.,order=4):
    y=b['end'][:,0]
    tags=[];keys=[];points0=[]
    section=[]
    ang,H,prior,E=mark_grid(d,order,size,radius)
    for i in range(0,len(y),128):
        k=slice(i,i+128)
        g,a=input_data(b['z'][k],b['t'][k],d)
        Z=stack(unstack(y[k])[:,None]*unstack(ang)[None])
        n=len(Z)
        C=stack(a['last'])+a['bias']
        v=C[:,:,None]+(a['D'].reshape(4*n,-1)@H.T).reshape(n,4,-1)
        X=(Z-v.transpose(0,2,1))@a['W'].transpose(0,2,1)
        xx=inner(X,X)
        p=prior-.5*xx;full=logsumexp(p,axis=1)
        score0=full-np.linalg.slogdet(a['L'])[1]-2.*np.log(2.*np.pi)
        if len(prior)>keep:
            idx=np.argpartition(.2*xx-prior,keep-1,axis=1)[:,:keep]
            j=np.arange(n)[:,None]
            p=p[j,idx];X=X[j,idx];ids=idx
        else:ids=np.tile(np.arange(len(prior)),(n,1))
        ratio=p-full[:,None]
        d0=-np.expm1(logsumexp(ratio,axis=1))
        section.append(dict(points=X.astype(np.float32),ids=ids.astype(np.int32),logw=ratio.astype(np.float32),
                         logref=score0,mass=d0))
    return dict(feature=b['feature'],z=b['z'],t=b['t'],end=y,E=E,**join(section))
def pilot(k,r,order=4):
    if orbitfile(k,r).exists():return
    d=DESIGNS[k];s=seed(k,r)
    a=samples(d,s,order=order)
    v=load(dataset(k,r))
    e=max(abs(a[name][:,0]-score_label(v['a'],v['p'],name,8192)).max()for name in METHODS)
    f=abs(a['feature']-v['a']['feature']).max()
    assert max(e,f)<1.e-7
    b=holdout(d,valseed(k,r),2048)
    q=validation(b,d,order=order)
    dump(orbitfile(k,r),dict(s=s,a=a,b=q,score=e,feature=f))
def run(worker,total,reps=4):
    tic=time.perf_counter()
    for r in range(reps):
        for j,k in enumerate('ABCDEG'):
            if j%total!=worker:continue
            pilot(k,r)
            print(k,r,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
