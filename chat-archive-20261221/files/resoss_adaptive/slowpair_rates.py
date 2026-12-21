"""Probe equation (4) on physical paths; all modes, no moving frame."""
from slowpair_netgrid import *
from slowpair_study import sample
from period_store import load,dump
def vector(y,m):
    x=mix.position(y)
    s=mix.sensor(y,'diff')
    j=np.arange(y.shape[1]);a=(j-.5*(len(j)-1))/len(j)**1.5
    p=(np.einsum('nki,k->ni',y,a)*mix.averaged(x,m).conj()).real/s
    u=p.sum(1)
    return np.column_stack([u,5.*np.tanh(.2*u),p[:,0]*np.tanh(np.log(s[:,0]/.07**2)),
                          3.*np.tanh((p[:,1]-p[:,0])*.25)*np.tanh(abs(x[:,1])**2-1.)])
def real(d,m,la,order=4):
    K=d['K'];t=d['t']
    b=la/np.sqrt(K)
    def grad(y,t):
        score=mix.predict(y,m,la/K,thermal=order,clock=order+2)
        return (AMP*score/3.-t)[:,None]/b*vector(y,m)
    return .5*(grad(d['y'],t)+grad(d['ant'],-t))
def case(K,m,la,seed,n,full=True,extra=False):
    b=la/np.sqrt(K);scale=AMP*b
    d=sample(n,K,m,la,seed,'fit')
    z=d['proxy'];x=d['x'];t=d['t'];s=d['V']
    q=real(d,m,la)
    p,a=[vector(y,m)for y in proxy(x,z,t,m,la)]
    col={'uncontrolled':q}
    if extra:col['base_refine']=q-real(d,m,la,6)
    def probe(label,nodes,ablate):
        e=basis(z,x,s,nodes,m,la)
        def resid(key,cfg):
            r,v=cfg
            C=.5*((r-t)[:,None]*p+(v+t)[:,None]*a)/b
            col[key]=q-C
        R=np.random.default_rng(seed+2000)
        candidates=sphere(t,R)
        resid(label,conditional_values(e,t,candidates,scale))
        if ablate:
            for method in ('two','iid'):
                vals=sphere(t,R,method)
                resid(method,conditional_values(e,t,vals,scale))
            resid('tetra',tetra_values(e,t,tetra(t,R),scale))
    args=d['D'],d['v'],d['shared']
    for m0 in ([1,2,4]if full else[2,4]):
        probe('grid'+str(m0**3),orbit(*args,m0,m0,2),False)
    for bits in ([3,4,5,6]if full else[3,6]):
        probe('net'+str(2**bits),digital(*args,bits),bits==6)
    r=mix.averaged(x,m)
    I=(1.-K**(-2.))*(abs(r)**2/s).sum(1)/12.
    return col,(4./45.*AMP*AMP*I**2)
CFG=[(la,m)for la in (.03,1.) for m in (1,3)]
KK=(12,24,48,96,192,384,768,1536)
N=2048
def job(i,j):
    la,m=CFG[i];K=KK[j]
    key=3320000000+i*1000000+j*20000
    ts=time.perf_counter()
    measures=[];bounds=[];ref=[]
    n=min(128,24576//K)
    for r in range(N//n):
        z,bnd=case(K,m,la,key+r,n,True,r*n<256)
        if 'base_refine'in z:ref.append(z.pop('base_refine'))
        measures.append(z);bounds.append(bnd)
    rows=[];names=list(z)
    q=np.stack([np.concatenate([u[k]for u in measures]) for k in names])
    if not np.isfinite(q).all():raise ArithmeticError
    for p in (1,4):
        stat=q[:,:,:p];before=stat[0]
        center=stat.mean(1)
        ratio=np.var(stat,1,ddof=1).sum(1)
        for k,label in enumerate(names):
            diff=before-stat[k]
            st=diff.std(0,ddof=1)/np.sqrt(len(diff))
            z=abs(diff.mean(0))/np.maximum(1.e-18,st)
            rows.append(dict(i=i,j=j,m=m,la=la,K=K,p=p,n=N,key=label,
                mean0=center[k,0],mean_norm=np.linalg.norm(center[k]),second=(stat[k]**2).sum(1).mean(),
                var=ratio[k],rel=ratio[k]/ratio[0],Krel=ratio[k]*K/ratio[0],
                lower=np.mean(np.concatenate(bounds)),center_z=z.max(),
                quad_rel=np.mean(np.sum(np.concatenate(ref)[:,:p]**2,1))/ratio[0]))
    print(i,j,m,la,K,round(time.perf_counter()-ts,2),'sec',flush=True)
    return rows
def run(worker,total):
    for i in range(len(CFG)):
        for j in range(len(KK)):
            if (i+len(CFG)*j)%total!=worker:continue
            dest=f'slowpair_cache/rate_{i}_{j}'
            (ROOT/'slowpair_cache').mkdir(exist_ok=True)
            if (ROOT/(dest+'.csv')).exists():continue
            save(dest,job(i,j))
def report():
    rows=[];slopes=[]
    for i in range(len(CFG)):
        z=[]
        for j in range(len(KK)):z.extend(table(f'slowpair_cache/rate_{i}_{j}'))
        rows.extend(z)
        for key in sorted(set(r['key']for r in z)):
            for p in (1,4):
                v=[r for r in z if r['key']==key and int(r['p'])==p]
                x=np.log([float(r['K'])for r in v])
                y=np.log([float(r['var'])for r in v])
                slopes.append(dict(i=i,m=v[0]['m'],la=v[0]['la'],p=p,key=key,
                    full=np.polyfit(x,y,1)[0],tail=np.polyfit(x[-5:],y[-5:],1)[0],
                    first=v[0]['rel'],last=v[-1]['rel'],quad=v[-1]['quad_rel']))
    save('slowpair_rates',rows)
    save('slowpair_slopes',slopes)
    print(len(rows),len(slopes),max(float(r['center_z'])for r in rows))
if __name__=='__main__':
    if len(sys.argv)==1:report()
    else:run(*map(int,sys.argv[1:]))
