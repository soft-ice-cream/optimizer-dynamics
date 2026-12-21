"""Independent replication of the zero-coupling variational fit. See space_protocol.md."""
from adaptive_space import *
import paired_stats as ps
from scipy.stats import binomtest,ttest_1samp
REPS=16
PLANS={
    'neural':('conv','all','variational'),
    'stencil':('stencil','all','variational'),
    'dynamic':('conv','dyn','variational'),
    'local':('plain','all','variational'),
    'response':('conv','all','response')}
CASES_SPACE=[
    ('half',12,.06,.5,False),('full',12,.06,1.,False),('short',12,.015,1.,False),
    ('len6',6,.06,.5,False),('len24',24,.06,.5,False),('len48',48,.06,.5,False),
    ('stress',12,.06,.5,True),('shortstress',24,.015,1.,True)]
OUT=ROOT/'space_models'
def destination(i,key):return OUT/f'rep{i:02d}_{key}.npz'
def fit(i):
    OUT.mkdir(exist_ok=True)
    s=1020000000+10000*i
    raw=sa.draw(3072,s,.06,0.,'off',view='raw')[:,0]
    train=make_data(raw,.06)
    stats=[]
    for key,(mode,use,loss) in PLANS.items():
        z=destination(i,key)
        if not z.exists():
            now=time.perf_counter()
            target=None
            if loss=='response':
                target=np.concatenate([grid(y,fetch(y,.06),.06,p=5,physical=True) for y in np.split(raw,12)])
            mid=time.perf_counter()
            bank=make_path(train,mode=mode,use=use,pre='rank',seed=s+1000,loss=loss,teacher=target)
            end=time.perf_counter()
            bank[0].update(teacher_seconds=mid-now,train_seconds=end-mid,seed=s)
            save_bank(z,bank)
        a=load_bank(z)
        assert int(a[0]['seed'])==s
        n=sum(p.size for obj in a for k,p in obj.items() if k.startswith('body.'))
        stats.append(dict(rep=i,key=key,parameters=n,n=3072,teacher_seconds=float(a[0]['teacher_seconds']),
                         train_seconds=float(a[0]['train_seconds'])))
    return stats
def directions(x,bank):
    for pre in ('rank','block','diag'):
        for i,w in enumerate(path(x,pre=pre,steps=4),1):
            yield pre,i,w
    for j,w in rs.pcg(x,(1,2,3,4,5),'block','zero').items():
        yield 'pcg0',j,w
    for key,m in bank.items():
        for i,w in enumerate(path(x,m),1):
            if i>=2:yield key,i,w
def metrics(x,w,g,lam):
    a,b=product(x,w)
    v=quadratic(w,x)
    ref=g[:,:,2]
    err=ref-2*b+v
    e=err/ref
    assert np.isfinite(e).all() and e.min()>-1.e-8
    frac=b**2/(ref*np.maximum(v,1.e-20))
    h=b/np.maximum(v,1.e-20)
    v0=assemble(a*h,b*h,x['log'])
    u=score(v0,lam)
    z=g.copy();z[:,0,0]=0.;z[:,1,0]=x['log']
    v=score(z,lam)
    f=score(g,lam)
    return dict(excess=e.mean(),energy=err.sum()/ref.sum(),q90=np.quantile(e,.9),q99=np.quantile(e,.99),
               fraction=frac.mean(),even=(frac**2).mean(),scale_error=np.max(abs(b-quadratic(w,x))),
               score_same=((u-v)**2).mean()/np.mean(v**2),score_full=((u-f)**2).mean()/np.mean(f**2),
               score_clock=((v-f)**2).mean()/np.mean(f**2))
def oracle(y,eps):
    g=grid(y,fetch(y,eps),eps,p=5,physical=True)
    g[:,1,0]=np.clip(g[:,1,0]-g[:,0,0],-14.,14.)
    g[:,0,0]=0.
    return g
def evaluate(i):
    bank={k:load_bank(destination(i,k)) for k in PLANS}
    rows=[]
    for j,(name,t,eps,lam,stress) in enumerate(CASES_SPACE):
        raw=physical_series(1030000000+i*100000+j*1000,512,t,eps,lam,stress)
        x=make_data(raw,eps)
        q=unit_system(x,eps)
        g=np.concatenate([oracle(y,eps) for y in np.split(raw,4)])
        last={}
        for key,k,w in directions(q,bank):
            a=metrics(x,w,g,lam)
            if key!='pcg0':assert a['scale_error']<1.e-8
            if key in last:assert a['excess']<last[key]+1.e-10
            last[key]=a['excess']
            rows.append(dict(rep=i,case=name,key=key,matvec=k,**a))
        del x,q,raw
    return rows
def report(rows):
    means=[];compare=[]
    for name,*_ in CASES_SPACE:
        case=[r for r in rows if r['case']==name]
        z={}
        for key,k in dict.fromkeys((v['key'],v['matvec']) for v in case):
            s=[r for r in case if r['key']==key and r['matvec']==k]
            assert len(s)==REPS and [r['rep'] for r in s]==list(range(REPS))
            w=np.array([r['excess'] for r in s])
            if k==3:z[key]=w
            m,l,h=ci(w)
            other=['energy','q90','q99','fraction','even','score_same','score_full','score_clock']
            means.append(dict(case=name,key=key,matvec=k,mean=m,low=l,high=h,
                               **{a:np.mean([r[a] for r in s]) for a in other}))
        for key in ['rank','stencil','dynamic','local','response']:
            d=z[key]-z['neural'];m,l,h=ci(d)
            success=(d>0.).sum();nz=(d!=0.).sum()
            compare.append(dict(case=name,key=key,delta=m,low=l,high=h,win=success,nz=nz,
                 p=ttest_1samp(d,0.).pvalue,sign=binomtest(success,nz,.5).pvalue if nz else 1.,
                 primary=1,holm='',holm_sign=''))
    assert ps.adjust(compare)==40
    aux=[dict(primary=1,p=r['sign'])for r in compare];assert ps.adjust(aux)==40
    for a,b in zip(compare,aux):a['holm_sign']=b['holm']
    save('space_means',means);save('space_comparison',compare)
def run():
    torch.set_num_threads(1)
    fit_stats=[];raw=[]
    for i in range(REPS):
        now=time.perf_counter()
        fit_stats.extend(fit(i));save('space_training',fit_stats)
        print('fit',i,round(time.perf_counter()-now,1),flush=True)
        f=OUT/f'metrics_{i:02d}.json'
        if not f.exists():
            a=evaluate(i)
            f.write_text(json.dumps(a,default=lambda v:float(v),allow_nan=False),encoding='utf8')
        a=json.loads(f.read_text(encoding='utf8'))
        raw.extend(a);save('space_reps',raw)
        print('test',i,round(time.perf_counter()-now,1),
              [round(100*r['excess'],3) for r in a if r['case']=='half' and r['matvec']==3],flush=True)
    report(raw)
if __name__=='__main__':run()
