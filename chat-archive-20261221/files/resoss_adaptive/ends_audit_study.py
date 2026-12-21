"""Independent endpoint study from ends_audit_protocol.md."""
from common import np,time,save,table,sys,ci
from period_core import draws
from period_bounded import simulate
from ends_features import AMP,geometry
from ends_data import external
import ends_audit_direct as direct
import ends_audit_local as local
from paired_stats import adjust
from scipy.stats import rankdata,ttest_1samp,binomtest

DESIGN=[(m,K,c)for K,c in ((12,.03),(12,.1),(12,.36),(12,1.),(12,8.64),(48,.1),(48,1.))for m in (1,2,3)]
CONFIGS={'local':{},'flat':dict(boundary=False),'plugin':dict(sensor=0),
         'cheap':dict(thermal=1,clock=2,sensor=5),'stationary':dict(moving=False),
         'fast':dict(thermal=1,clock=1,sensor=3)}
METHODS=('mixed','external','polar',*CONFIGS)
CONTRASTS=[('gain',method)for method in ('mixed','external','flat','plugin','cheap')]+[('auc','external')]

def pair(i,u,n=512):
    seed=2510000000+100000*i+100*u
    m,K,c=DESIGN[i]
    tau=c/K;s=AMP*tau*np.sqrt(K)
    d=draws(n,K,m,seed)
    a=simulate(d,m,AMP,tau)[0]
    b=simulate(d,m,-AMP,tau)[0]
    eps=d[9][:,:,:,0]+1j*d[9][:,:,:,1]
    gap=(a-b)/d[6][:,None,:]
    h=.5*(gap.conj()*eps).real.sum((1,2))
    shift=.25*(abs(gap)**2).sum((1,2))
    r=np.tanh(np.r_[h+shift,h-shift])
    return np.concatenate([a,b]),r,seed,m,K,c,tau,s

def predictions(method,y,m,tau,s):
    if method=='mixed':return s*geometry(y,m,tau)['mixed']
    if method=='external':return external(y,m,tau)
    if method=='polar':return direct.predict(y,m,tau)
    return local.predict(y,m,tau,**CONFIGS[method])

def metrics(f,r,s):
    if f.ndim!=1 or f.shape!=r.shape or len(f)%2:raise ValueError('Need equal-size pairs.')
    n=len(f)//2
    if n<2:raise ValueError('U statistic requires at least two independent pairs.')
    plus,minus=np.split(f,2)
    pair_sign=np.sign(plus-minus)
    order=rankdata(f,method='average')
    contrast=(2.*order-2.*n-1.)-np.r_[pair_sign,-pair_sign]
    auc=r@contrast/(4.*n*(n-1))
    independent=(order[:n].sum()-n*(n+1)*.5-(.5+.5*pair_sign).sum())/(n*(n-1))-.5
    p=np.tanh(f)
    signed=.5*(plus-minus).mean()
    # log cosh for small logits without subtracting log 2.
    u=abs(f);small=u<.5
    loss=np.empty_like(u)
    loss[small]=np.log1p(2.*np.sinh(.5*f[small])**2)
    loss[~small]=np.logaddexp(f[~small],-f[~small])-np.log(2.)
    A=loss.mean()
    return dict(gain=(signed-A)/(s*s),check_gain=(np.mean(r*f)-A)/(s*s),
                brier=np.mean((2*r-p)*p)/(s*s),auc=auc/s,raw_auc=independent/s,
                acc=np.mean(r*np.sign(f))/(2.*s),
                raw_acc=(np.sign(plus)-np.sign(minus)).mean()/(4.*s),
                seconds=0.,maxabs=u.max(),energy=np.mean(f*f)/(s*s))

def block(i,u):
    y,r,seed,m,K,c,tau,s=pair(i,u)
    out=[]
    methods=METHODS[u%len(METHODS):]+METHODS[:u%len(METHODS)]
    for name in methods:
        t=time.perf_counter()
        f=predictions(name,y,m,tau,s)
        elapsed=time.perf_counter()-t
        vals=metrics(f,r,s)
        vals['seconds']=elapsed
        if not np.isfinite(list(vals.values())).all():raise ArithmeticError('Nonfinite metric.')
        out.append(dict(i=i,m=m,K=K,c=c,u=u,n=len(f)//2,seed=seed,method=name,**vals))
    return out

def check():
    # Direct O(n^2) tied-rank formulas and finite-order quadrature sensitivity.
    gen=np.random.default_rng(2501000900)
    for n in (2,5,19):
        for s in (.0001,.1,.9):
            f=np.round(gen.normal(size=2*n)*s,1)
            r=np.tanh(gen.normal(size=2*n))
            y=metrics(f,r,s)
            v=np.sign(f[:,None]-f[None,:])
            use=np.arange(2*n)[:,None]%n!=np.arange(2*n)[None,:]%n
            q=.5*np.mean((v*(r[:,None]-r[None,:]))[use])
            h=.5*np.mean(v[:n,n:][~np.eye(n,dtype=bool)])
            assert abs(y['auc']*s-q)<1.e-13 and abs(y['raw_auc']*s-h)<1.e-13
    rows=[]
    for i in range(len(DESIGN)):
        y,r,seed,m,K,c,tau,s=pair(i,31,16)
        large=local.predict(y,m,tau,thermal=3,clock=5,sensor=13)
        for k in ('local','cheap','plugin'):
            a=predictions(k,y,m,tau,s)
            rows.append(dict(i=i,m=m,K=K,c=c,seed=seed,method=k,
                    relative_rms=np.linalg.norm(a-large)/np.linalg.norm(large),maxabs=abs(a-large).max()))
    save('ends_audit_quadrature',rows)

def run(worker=0,total=1):
    if not 0<=worker<total:raise ValueError('Worker index.')
    rows=[]
    for i in range(len(DESIGN)):
        if i%total!=worker:continue
        if not rows:block(i,30)
        t=time.perf_counter()
        chunk=sum([block(i,j)for j in range(24)],[])
        rows.extend(chunk)
        save(f'ends_audit_run_{worker}',rows)
        print(i,*DESIGN[i],round(time.perf_counter()-t,1),
           *[f"{k} {np.mean([r['gain']for r in chunk if r['method']==k]):.4f}"
             for k in ('mixed','external','local','cheap','flat')],flush=True)

def report(total=1):
    data=sum([table(f'ends_audit_run_{k}')for k in range(total)],[])
    assert len(data)==len(DESIGN)*len(METHODS)*24
    assert len({(x['seed'],x['method'])for x in data})==len(data)
    rows=[];pairs=[]
    for i,(m,K,c) in enumerate(DESIGN):
        sub=[q for q in data if int(q['i'])==i]
        v={}
        for k in METHODS:
            line=sorted([q for q in sub if q['method']==k],key=lambda z:int(z['u']))
            assert [int(x['u'])for x in line]==list(range(24))
            for key in list(line[0])[8:]:
                a=np.array([float(q[key])for q in line])
                v[k,key]=a
                avg,lo,hi=ci(a)
                rows.append(dict(i=i,m=m,K=K,c=c,method=k,key=key,mean=avg,lo=lo,hi=hi,median=np.median(a)))
        for key,other in CONTRASTS:
            d=v['local',key]-v[other,key]
            p=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(d.mean())<1.e-14)
            plus=int((d>0.).sum());nz=int((d!=0.).sum())
            sign=binomtest(plus,nz).pvalue if nz else 1.
            avg,lo,hi=ci(d)
            pairs.append(dict(i=i,m=m,K=K,c=c,key=key,other=other,mean=avg,lo=lo,hi=hi,
                              plus=plus,p=p,sign=sign,primary=1,holm='',holm_sign=''))
    assert adjust(pairs)==126
    other=[dict(q,p=q['sign']) for q in pairs];assert adjust(other)==126
    for a,b in zip(pairs,other):a.update(holm_sign=b['holm'])
    save('ends_audit_summary',rows)
    save('ends_audit_contrasts',pairs)
    for key,k in CONTRASTS:
        group=[r for r in pairs if (r['key'],r['other'])==(key,k)]
        print(key,k,*[sum(r[metric]<.05 and h*r['mean']>0 for r in group)
                    for metric in ('holm','holm_sign') for h in (1.,-1.)])

if __name__=='__main__':{'run':run,'report':report,'check':check}[sys.argv[1]](*map(int,sys.argv[2:]))
