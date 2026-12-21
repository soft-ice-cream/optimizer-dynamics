"""Energy crossing predictions. Training prefixes only. No simulated continuation used for fitting."""
from states import *
import csv
from scipy.stats import t
KEYS=('add','linear','phase','sde')
if 'long' in sys.argv:
    H=192
    sys.argv.remove('long')
PREFIX='long_' if H==192 else ''
def save(name,rows):
    with (OUT/(PREFIX+name+'.csv')).open("w",encoding="utf-8",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def predict(z,M=4096,nsub=8,alt=0,baseline_limit=None):
    beta,eta=float(z['beta']),float(z['eta'])
    lam=z['vals'][-1]
    g=z['gi'];h=z['hi'];g0=g.mean()
    v=z['v']@z['u']
    a=1+beta-eta*lam
    Delta=beta-a*a/4
    assert Delta>0
    theta=np.arccos(a/(2*np.sqrt(beta)))
    def E(x,y):return (x-.5*a*y)**2+Delta*y*y
    x0=g0/lam
    old=x0-v
    Q0=E(x0,old)
    D=g.var()/B
    U=h.var()/B
    center=g-g0-(h-lam)*x0
    Dc=center.var()/B
    limit=1.5*max(Q0,eta**2*D/(1-beta)) if baseline_limit is None else baseline_limit
    obs=dict(r=int(z['r']),m=int(z['m']),k=int(z['k']),beta=beta,eta=eta,
             lam=lam,lam2=z['vals'][-2],theta=theta,turns=theta/(-np.log(beta)*2*np.pi),
             window_turns=H*theta/(2*np.pi),U=U,D=D,Dc=Dc,x0=x0,v=v,start=Q0,limit=limit)
    rng=np.random.default_rng(100000000+int(z['seed'])+alt*10000000)
    xa,ya,xc,yc=[np.full(M,t)for t in (x0,old,x0,old)]
    Q=np.full(M,Q0)
    crossed={k:np.zeros(M,dtype=bool)for k in KEYS}
    for step in range(H):
        batch=rng.integers(len(g),size=(M,B))
        dg=g[batch].mean(1)-g0
        dh=h[batch].mean(1)-lam
        # Additive fluctuation at the checkpoint.
        xa,ya=a*xa-beta*ya-eta*dg,xa
        # Same batch realization, gradient and curvature fluctuations correlated.
        xc,yc=a*xc-beta*yc-eta*(dg+dh*(xc-x0)),xc
        # Uniform phase on E(x,y)=Q. Also integrate over the initial phase.
        phi=rng.uniform(-np.pi,np.pi,M)
        x=np.sqrt(beta*Q/Delta)*np.cos(phi)
        y=np.sqrt(Q/Delta)*np.cos(phi-theta)
        if step==0:assert np.allclose(E(x,y),Q,rtol=1e-11,atol=1e-16)
        new=a*x-beta*y-eta*(dg+dh*(x-x0))
        Q=E(new,x)
        e={'add':E(xa,ya),'linear':E(xc,yc),'phase':Q}
        for k,q in e.items():
            assert np.isfinite(q).all()
            crossed[k]|=q>limit
    # Approximate one-step drift and leading variance after phase integration.
    # Truncate negative proposals; crossings observed at integer updates only.
    s=np.full(M,Q0)
    noise0=eta**2*Dc
    shift=eta**2*beta*U/(2*Delta)
    clipped=0
    for i in range(H):
        for j in range(nsub):
            m=(beta-1+shift)*s+noise0
            var=beta*s*(2*noise0+shift*s)
            s=s+m/nsub+np.sqrt(var/nsub)*rng.standard_normal(M)
            clipped+=np.count_nonzero(s<0)
            s=s.clip(0)
        crossed['sde']|=s>limit
    e.update(sde=s)
    obs.update(clip=clipped/(nsub*M*H),curv_ratio=shift/(1-beta))
    for k in KEYS:
        obs[k]=crossed[k].mean()
        obs[k+'_terminal']=e[k].mean()
    return obs
def assess(obs):
    stem="paths_" if H==32 else "extended_"
    p=OUT/(stem+"{r}_{m}_{k}.npz".format(**obs))
    with np.load(p)as u:
        loss=u['loss'].astype(float)
        s=u['shift'].astype(float)
    beta,eta=obs['beta'],obs['eta']
    a=1+beta-eta*obs['lam']
    x=s+obs['x0']
    q=x[1:]**2-a*x[1:]*x[:-1]+beta*x[:-1]**2
    assert q.shape==(H,N)and q.min()>=-1e-10
    cross=(q>obs['limit']).any(0)
    spike=(loss[1:]>1.10*loss[0]).any(0)
    obs.update(actual=cross.mean(),actual_terminal=q[-1].mean(),p_loss=spike.mean(),
               both=(spike&cross).mean(),loss0=loss[0].mean(),loss32=loss[-1].mean())
    return obs
def ci(v):
    v=np.array(v)
    half=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return dict(mean=v.mean(),low=v.mean()-half,high=v.mean()+half)
def summary(rows,label):
    tab=[];pairs=[]
    assert len(rows)==len(set((r['m'],r['k'],r['r'])for r in rows))==108
    for m in [-1,0,1,2]:
        q=[r for r in rows if m==-1 or r['m']==m]
        def avg(k):return np.mean([r[k]for r in q])
        def med(k):return np.median([r[k]for r in q])
        info=dict(m=m,count=len(q),cycles=med('turns'),window=med('window_turns'),
                  pE=avg('actual'),pL=avg('p_loss'),joint=avg('both'),
                  ratio=med('curv_ratio'),clip=avg('clip'))
        print('group',m,*[f'{k}={v:.5g}' for k,v in info.items()if k!='m'])
        for name in KEYS:
            err=np.array([r[name]-r['actual']for r in q])
            item=dict(**info,model=name,forecast=avg(name),mae=np.abs(err).mean(),mse=(err**2).mean())
            tab.append(item)
            print(name,*[round(item[k],5)for k in ('forecast','mae','mse')])
        for a,b in [('phase','linear'),('sde','linear'),('linear','add'),('phase','add'),('sde','add')]:
            def score(v,name):return abs(v[name]-v['actual'])
            diff=[np.mean([score(x,a)-score(x,b)for x in q if x['r']==r])for r in range(R)]
            pairs.append(dict(m=m,model=a,reference=b,**ci(diff),wins=sum(np.array(diff)<0)))
    save('means'+label,tab);save('paired'+label,pairs)
def run(w,n,alt):
    rows=[]
    tic=time.perf_counter()
    for r in range(w,R,n):
        for m in range(3):
            for k in CHECK:
                with np.load(OUT/f'state_{r}_{m}_{k}.npz')as z:
                    pred=predict(z,4096,8 if not alt else 32,alt)
                rows.append(assess(pred))
        print(r,round(time.perf_counter()-tic,2),flush=True)
    save(f'forecast_{alt}_{w}',rows)
def read(alt=0):
    rows=[]
    for w in range(4):
        with (OUT/(PREFIX+f'forecast_{alt}_{w}.csv')).open(encoding='utf8')as f:
            rows.extend([{k:float(v)for k,v in r.items()}for r in csv.DictReader(f)])
    return rows
if __name__=='__main__':
    if sys.argv[1]=='report':
        alt=int(sys.argv[2])
        summary(read(alt),str(alt))
    else:run(*map(int,sys.argv[1:]))
