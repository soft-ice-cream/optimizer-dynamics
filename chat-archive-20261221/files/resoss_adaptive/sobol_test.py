"""Randomized QMC, ablations and normalized-gradient tests at weak coupling."""
from sobol_paths import *
import paired_stats as ps
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import ttest_1samp
REPS=24
LAM=(1.,.5,.25,.125,.0625,.03125)
PRIMARY=('iid','sobol','latin','initial','initial_sensor','cycle_sobol','transfer')
RULES={'iid':('iid','raw',1,True),'sobol':('sobol','raw',1,True),'latin':('latin','raw',1,True),
    'initial':('iid','initial',4,True),'initial_sensor':('iid','initial_sensor',4,True),
    'cycle':('iid','full',4,True),'cycle_sobol':('sobol','full',4,True),
    'sobol_global':('sobol','raw',1,False)}
def full_gradient(w,A,norm,law,c):
    h,f=A
    x=(f-norm[0])/norm[1]
    d,y=design(h,law,c)
    return np.concatenate([a.ravel() for a in gradients(x,d,y,w)])
def check():
    u=uniforms(1024,719000000,'iid')
    x=simulate(u,.06,.5,'rotate_output',4)
    norm=normalizer(719001000,.06,'slim')
    h,f=encode(x,kind='slim')
    f=(f-norm[0])/norm[1]
    moment=(f*h[:,:,None]).mean(1)
    a=abs(moment).max()
    assert a<1.e-10
    # Scaling design exactly with c: c^2 times normalized gradients equals the physical loss derivative.
    z=simulate(u[:64],.06,.25,'full',4)
    H,F=encode(z,kind='slim')
    w=sc.init(F.shape[-1],32,2,np.random.default_rng(719002000))
    c=.3*.25**2
    G=full_gradient(w,(H,F),norm,'orbit4',c)*c**2
    rng=np.random.default_rng(719002001)
    dirs=[rng.normal(size=k.shape) for k in w]
    def loss(t):
        vals=sc.forward(((F-norm[0])/norm[1]).reshape(-1,F.shape[-1]),[a+t*b for a,b in zip(w,dirs)])[0]
        q=(vals[:,0]+1j*vals[:,1]).reshape(H.shape)*c
        return (.5*(abs(H)**2+.02)*abs(q)**2-(H*q).real).mean()
    b=abs((loss(1.e-6)-loss(-1.e-6))/2.e-6-G@np.concatenate([v.ravel() for v in dirs]))
    assert b<1.e-9
    record('sobol_loss_check',dict(rotate_output=a,gradient=b))
def build(j):
    path=ROOT/'samplers'/f'rep_{j:02d}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as f:assert 'shift' in f
        return
    t=time.perf_counter()
    s=720000000+100000*j
    e=740000000+100000*j
    norm=normalizer(s+50,.06,'slim')
    # Same scale and frozen parameters in every independent gradient replicate.
    ref=normalizer(719005000,.06,'slim')
    theta=sc.init(len(ref[0]),32,2,np.random.default_rng(719005100))
    P={};Gs=[];times=[];shifts=[];clocks=[];checks=[]
    order=np.random.default_rng(s+4000)
    obj={}
    for k,lam in enumerate(LAM):
        models={};grad={};TM={};gen={}
        for key in order.permutation(list(RULES)):
            scheme,rule,L,local=RULES[key]
            t0=time.perf_counter()
            X=simulate(uniforms(4096//L,s+100,scheme),.06,lam,rule,L,local)
            A=encode(X,kind='slim')
            gen[key]=time.perf_counter()-t0
            law='raw' if L==1 else 'orbit4'
            c=.3*lam**2
            grad[key]=full_gradient(theta,A,ref,law,c)
            t0=time.perf_counter()
            models[key]=fit(A,norm,law,c,s+10000,steps=64,rows=512)
            TM[key]=time.perf_counter()-t0+gen[key]
            if key in ('iid','sobol','cycle'):
                models[key+'_fixed']=fit(A,norm,law,.3,s+10000,steps=64,rows=512) if lam!=1. else models[key]
        if lam==1.:P={key:models[key] for key in ('iid','sobol','cycle')}
        models.update(transfer=P['iid'],transfer_sobol=P['sobol'],transfer_cycle=P['cycle'])
        labels=sorted(models);gnames=sorted(grad)
        Gs.append([grad[q] for q in gnames])
        times.append([TM[q] for q in gnames])
        clocks.append([gen[q] for q in gnames])
        X=paths(4096,e+100,.06,lam,'orbit5')
        z=representation(X.reshape(-1,12,2),kind='slim')
        v=np.column_stack([forward(z,models[q],norm) for q in labels])
        mean=np.sqrt(2.)*v.real.mean(0)
        rms=np.sqrt(np.mean(abs(v)**2,axis=0))
        shifts.append(mean/(lam*lam*rms))
        checks.append(rms)
        if k in (0,1):
            seed=e+10000+30000*k
            n=64 if k==0 else 512
            tX=hs.measured(16384,seed,.06,False,True,lam)
            z=representation(tX,kind='slim')
            z0=np.column_stack([forward(z,models[q],norm) for q in labels])
            ph=np.exp(2j*np.pi*np.random.default_rng(seed+8000).random((len(tX)//n,100,n)));ph[:,0]=1.
            obj['power'+str(k)]=ps.choices(z0,n,ph)[:,0]
    np.savez_compressed(path,labels=labels,gradient_keys=gnames,G=Gs,shift=shifts,norm=checks,
        total=times,gen=clocks,**obj)
    print(j,round(time.perf_counter()-t,1),{k:round(float(shifts[-1][labels.index(k)]),3)
          for k in ('iid','sobol','cycle','cycle_sobol','transfer')},flush=True)
def summary():
    data=[]
    for j in range(REPS):
        with np.load(ROOT/'samplers'/f'rep_{j:02d}.npz',allow_pickle=False) as obj:data.append(dict(obj))
    labels=list(data[0]['labels']);gnames=list(data[0]['gradient_keys'])
    assert all(list(d['labels'])==labels and list(d['gradient_keys'])==gnames for d in data)
    grad=[];stats=[];diff=[];seedstats=[]
    for i,lam in enumerate(LAM):
        c=.3*lam**2
        G=np.array([d['G'][i] for d in data])
        V=G.var(0,ddof=1).sum(-1)
        Q=np.array([d['shift'][i] for d in data])
        assert np.isfinite(Q).all() and np.isfinite(V).all()
        for j,key in enumerate(gnames):
            # Each gradient is multiplied by c^2, hence its variance by c^4.
            direct=np.var(c**2*G[:,j],axis=0,ddof=1).sum()
            assert np.isclose(direct,V[j]*c**4,rtol=1.e-11,atol=0.)
            grad.append(dict(lam=lam,key=key,normalized=V[j],physical=direct,ratio=V[j]/V[gnames.index('iid')],
                    time=np.median([d['total'][i,j] for d in data]),gen=np.median([d['gen'][i,j] for d in data])))
        summary={'direction':Q}
        if i<2:summary['power']=np.array([(d['power'+str(i)]<=5).mean(0) for d in data])
        for metric,A in summary.items():
            for j,key in enumerate(labels):
                x,l,h=ci(A[:,j])
                stats.append(dict(lam=lam,key=key,metric=metric,mean=x,low=l,high=h,reps=REPS))
                seedstats.extend(dict(lam=lam,key=key,metric=metric,rep=t,value=q) for t,q in enumerate(A[:,j]))
                if key=='cycle':continue
                B=A[:,labels.index('cycle')]-A[:,j]
                u,a,b=ci(B)
                p=ttest_1samp(B,0.).pvalue if B.std()>1.e-14 else float(abs(u)<1.e-14)
                priority=metric=='direction' and lam in (.5,.03125) and key in PRIMARY
                diff.append(dict(lam=lam,other=key,metric=metric,delta=u,low=a,high=b,p=p,primary=int(priority),holm=''))
    for key in gnames:
        sub=[r for r in grad if r['key']==key]
        e=np.polyfit(np.log(LAM[-3:]),np.log([r['physical'] for r in sub[-3:]]),1)[0]
        for r in sub:r['slope']=e
    assert ps.adjust(diff)==14
    save('sobol_stats',stats);save('sobol_gradients',grad);save('sobol_differences',diff);save('sobol_seeds',seedstats)
def run():
    check();(ROOT/'samplers').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(build,range(REPS)))
    summary()
if __name__=='__main__':run()
