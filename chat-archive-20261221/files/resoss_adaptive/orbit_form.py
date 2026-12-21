"""Independent study of angular residual distributions in two tasks."""
from orbit_score import *
from orbit_net import Branch,train_mix
from orbit_tune import COMMON,hyper
from quotient_variance import reduced
from coframe_fit import ridge,predict_ridge
CASES=[(k,r)for r in range(20)for k in 'ABCD']
MAIN='clock_microphase'
ALL=COMMON+['shared','ridge','joint']
RIVALS=['anchor','analytic','plain','along_microphase','clock_micro','shared','ridge','joint']
def seed(k,r):return 3950000000+1000000*'ABCD'.index(k)+40000*r
def dat(k,r):return ROOT/'orbitform_cache'/f'data_{k}_{r:02d}.npz'
def model(k,r):return ROOT/'orbitform_models'/f'model_{k}_{r:02d}.npz'
def results(k,r):return ROOT/'orbitform_scores'/f'score_{k}_{r:02d}.npz'
def tag(n,key):return f'{n}_{key}' if key!='anchor'else key
def chunk(z,t,d,s,order=4):
    g,a=input_data(z,t,d)
    y=reduced(a,g,z,t,d,s)
    occ,T,ll=labelled(a,y['end'],d,order)
    F=basis(y['angle'],order)
    out=dict(feature=a['feature'],occ=occ,plain=T,joint_occ=F)
    for key in COMMON[1:]:out[key]=T-ctrl(a,d,y,order,key)
    # Joint moment objective. The zero-mean term is weighted by the true gate.
    out['joint']=F[:,:,None]*y['raw'][:,None]-T+out['along_microphase']
    assert abs(out['joint'][:,0]-y['microphase']).max()<2.e-7
    return out
def data(d,s,n=8192):
    z,t=conditions(n,s)
    return join([chunk(z[j:j+1024],t[j:j+1024],d,s+1+100*(j//1024))for j in range(0,n,1024)])
def generate(k,r):
    if dat(k,r).exists():return
    s=seed(k,r)
    tic=time.perf_counter()
    h=data(DESIGNS[k],s)
    dump(dat(k,r),dict(seed=s,a=h,elapsed=time.perf_counter()-tic))
def config(n):
    J,h=hyper(n)
    rows=[v for v in table('orbit_tune_selection')if int(v['n'])==n]
    assert all(int(v['count'])==16 and int(v['J'])==J and float(v['variation'])==h for v in rows)
    c={v['key']:(int(v['steps']),float(v['penalty']),float(v['shrink']),h)for v in rows}
    c['joint']=c[MAIN]
    c['shared']=(150,.2,1.,0.)if n==2048 else (300,.05,1.,0.)
    return c
def fit(k,r,device='cuda'):
    if model(k,r).exists() or not dat(k,r).exists():return
    m=load(dat(k,r));s=seed(k,r);a=m['a']
    assert int(m['seed'])==s
    w={'seed':s,'elapsed':float(m['elapsed'])};log=[]
    for n in BUDGET:
        J,_=hyper(n);entries=config(n)
        cases=[Branch('clock_microphase' if key=='shared'else key,v,p)for key,(j,p,x,v)in entries.items()]
        t=time.perf_counter()
        for j,group in train_mix(a,DESIGNS[k],cases,s+30000,n,J,sorted(set(v[0]for v in entries.values())),device):
            for key,h in zip(entries,group):
                l,p,shrink,v=entries[key]
                if l!=j:continue
                out=tag(n,key)
                w[out]=dict(h,shrink=shrink)
                log.append(dict(group=k,r=r,key=out,s=s,n=n,steps=j,penalty=p,shrink=shrink,variation=v,J=J,
                           elapsed_batch=time.perf_counter()-t,export=h['export'],distinct=h['distinct']))
        info={}
        x=standard(a['feature'][:n],info)
        w[tag(n,'ridge')]=dict(info,beta=ridge(x,a['joint'][:n,0],.03))
    assert len(log)==12
    save(f'orbitform_train_{k}_{r:02d}',log)
    dump(model(k,r),w)
def alternative(t,seed0):
    rng=np.random.default_rng(seed0+26000)
    n=len(t)
    i=np.arange(n);j=rng.integers(0,2,size=n)
    step=.1*(1.+rng.integers(0,2,size=n))
    u=t.copy()
    g=np.floor((t[i,j]+.8)/step).astype(int)
    u[i,j]+=step*(1.-2.*(g%2))
    assert np.max(abs(u))<=.8+1.e-9
    return u,j,step
def predictions(g,a,d,w):
    n0=len(a['feature'])
    pred={'anchor':np.zeros((n0,14))}
    clip={}
    for n in BUDGET:
        J,_=hyper(n)
        pred[tag(n,'analytic')]=pure(g,a,d,J)
        for k in ALL:
            h=w[tag(n,k)]
            if k=='ridge':
                v=predict_ridge(standard(a['feature'],h),h['beta'])
                u,C,flag=parameters(v)
                pred[tag(n,k)]=vector(u,C+outer(u,u)-np.eye(4))
                clip[tag(n,k)]=flag
            else:
                V=infer(a,h)
                if k=='shared':
                    assert abs(V-V[:,:1]).max()<1.e-9
                    V=V[:,0]
                pred[tag(n,k)]=V
    return pred,clip
def score_models(z,t,Y,d,w,size=None,radius=9.,cut=52.,batch=128):
    vals=[];freq=[];clip=[]
    for i in range(0,len(z),batch):
        h=slice(i,i+batch)
        g,a=input_data(z[h],t[h],d)
        pred,c=predictions(g,a,d,w)
        u,q=marginal(a,Y[h],d,pred,size,radius,cut)
        vals.append(u);freq.append(q);clip.append(np.stack(list(c.values()),1))
    v=np.concatenate(vals)
    if not np.isfinite(v).all():raise ArithmeticError('invalid score')
    return list(pred),v,np.concatenate(freq),np.concatenate(clip)
def binary(L,H):
    z=L-H
    g=np.log(2.)-np.logaddexp(0.,-z)
    acc=(z>0.).astype(float)+.5*(z==0.)
    brier=expit(-z)**2
    return g,acc,brier
def evaluate(k,r):
    if results(k,r).exists()or not model(k,r).exists():return
    s=seed(k,r);d=DESIGNS[k]
    w=load(model(k,r))
    assert int(w['seed'])==s
    b=holdout(d,s)
    u,j,step=alternative(b['t'],s)
    u2=alternative(u,s)[0]
    assert abs(u2-b['t']).max()<1.e-10
    Y=b['end'];z=b['z']
    tic=time.perf_counter()
    keys,raw,ct,clip=score_models(z,b['t'],Y,d,w)
    t1=time.perf_counter()
    names,alt,ct0,other=score_models(z,u,Y,d,w)
    t2=time.perf_counter()
    assert keys==names
    safe=guarded(raw,Y);second=guarded(alt,Y)
    gain,acc,brier=binary(safe,second)
    base=binary(raw,alt)[0]
    idx=np.unique(np.r_[np.arange(16),raw[:,:,0].min(1).argmin(),alt[:,:,0].min(1).argmin(),gain.min((1,2)).argmin()])
    err=[]
    for t,p in ((b['t'],raw),(u,alt)):
        _,check,_,_=score_models(z[idx],t[idx],Y[idx],d,w,2*mesh(d),11.,0.)
        err.append(abs(check-p[idx]).max(axis=(0,1)))
    def blocks(v):return v.reshape(64,-1,len(keys)).mean(1)
    def diff(v):return (v-v[:,:,:1]).astype(np.float32)
    dump(results(k,r),dict(seed=s,keys=np.array(keys),raw=blocks(raw),ll=blocks(safe),binary=blocks(gain),
        altbase=blocks(base),acc=blocks(acc),brier=blocks(brier),peak=b['peak'],
        change=diff(safe),local=diff(gain),dimension=j.astype(np.int8),step=step,
        pos=err[0],neg=err[1],seconds=t1-tic,alt_seconds=t2-t1,keep=np.array([ct.mean(),ct0.mean()]),
        clip=np.stack([clip.mean(0),other.mean(0)])))
def study(what,worker=0,total=1,start=0,last=80):
    if what=='train':
        import torch
        torch.set_num_threads(1)
        print(torch.cuda.get_device_name(),flush=True)
    fn={'data':generate,'train':fit,'test':evaluate}[what]
    t=time.perf_counter()
    for i,(k,r)in enumerate(CASES):
        if i%total==worker and start<=i<last:
            fn(k,r)
            print(what,i,k,r,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':study(sys.argv[1],*map(int,sys.argv[2:]))
