"""Locked experiment for a neural selector built on a finite phase prior."""
from gate_discrete import *
from gate_fit import *
from markov_report import contrast,adjust
CASES=[(k,r)for r in range(20)for k in GROUPS]
HOLD=1536
BUDGET=(512,2048,8192)
MAIN='local_slow'
TRIALS=['local_plain','local_full','local_linear','local_anti','local_plain_raw',
        'local_plain_gaussian','local_plain_physical','local_full_physical',
        'slow_slow','slow_plain','slow_full','slow_linear','slow_anti','micro_slow',MAIN]
BASES=('first','second','poly','odd','bias','student','prior','global')
PRIMARY=['first','poly','bias','prior','global','local_plain','local_plain_gaussian',
         'local_plain_raw','local_full','local_linear','local_anti','local_full_physical','slow_slow']
def key(n,name):return f'{n}_{name}'if name not in BASES[:-1]else name
def seed(k,r):return 3980000000+1000000*GROUPS.index(k)+40000*r
def trainpath(k,r):return ROOT/'gateform_cache'/f'train_{k}_{r:02d}.npz'
def testpath(k,r):return ROOT/'gateform_data'/f'test_{k}_{r:02d}.npz'
def modelpath(k,r):return ROOT/'gateform_models'/f'net_{k}_{r:02d}.npz'
def scorespath(k,r):return ROOT/'gateform_scores'/f'score_{k}_{r:02d}.npz'
def select():
    rows=table('gate_dev_grid')
    out=[]
    for n in BUDGET:
        for name in TRIALS:
            source=name.removesuffix('_physical')
            d={}
            for a in rows:
                if int(a['n'])!=n or a['name']!=source or float(a['coeff'])!=1.:continue
                k=(int(a['steps']),float(a['reg']))
                d.setdefault(k,[]).append(float(a['gain']))
            assert len(d)==9 and all(len(v)==14 for v in d.values())
            q=max(d,key=lambda j:np.mean(d[j]))
            out.append(dict(n=n,name=name,based=source,steps=q[0],reg=q[1],score=np.mean(d[q]),count=len(d[q])))
    save('gate_selection',out)
def setup(n):
    q=[v for v in table('gate_selection')if int(v['n'])==n]
    assert [v['name']for v in q]==TRIALS
    cfg=[];steps=[]
    for a in q:
        F=a['name'].split('_')
        cfg.append(Config(F[0],F[1],float(a['reg']),raw=('raw'in F),gaussian=('gaussian'in F),physical=('physical'in F)))
        steps.append(int(a['steps']))
    assert [c.name()for c in cfg]==TRIALS
    return cfg,steps
def generate(k,r):
    d=SPEC[k];s=seed(k,r)
    if not trainpath(k,r).exists():
        start=time.perf_counter()
        a=sample(d,max(BUDGET),s,rounding=STEPS)
        dump(trainpath(k,r),dict(seed=s,a=a,sec=time.perf_counter()-start))
    if not testpath(k,r).exists():
        start=time.perf_counter()
        b=holdout(d,s,HOLD)
        Y=b['end'][:,0]
        w=forecast(b['z'],b['t'],d,Y)
        dump(testpath(k,r),dict(seed=s,b=w,Y=Y,peak=b['peak'][:,0],sec=time.perf_counter()-start))
def device_settings():
    import torch
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(),flush=True)
def fit(k,r,device='cuda'):
    if modelpath(k,r).exists() or not trainpath(k,r).exists():return
    a=load(trainpath(k,r));s=seed(k,r)
    assert int(a['seed'])==s
    w={'s':s,'gen':a['sec']};z=a['a']
    for n in BUDGET:
        c,h=setup(n)
        start=time.perf_counter()
        for j,models in trainbank(z,n,c,s+30000,steps=sorted(set(h)),device=device):
            for name,t,p in zip(TRIALS,h,models):
                if j==t:w[key(n,name)]=p
        w['time'+str(n)]=time.perf_counter()-start
        for name in TENSORS:w['weights_'+key(n,name)]=emp(z,n,name)
    dump(modelpath(k,r),w)
def prediction(b,w):
    v=b['local']
    f=dict(first=v[:,0],second=v[:,1],odd=v[:,2],poly=v[:,3],bias=v[:,7],student=v[:,6],
           prior=logsumexp(v+np.log(PRIOR),axis=1))
    for n in BUDGET:
        for q in TRIALS:f[key(n,q)]=predict(b,w[key(n,q)])
        for j in TENSORS:
            m=w['weights_'+key(n,j)]
            f[key(n,'global'if j=='local'else 'global_'+j)]=logsumexp(b[j]+np.log(m),axis=1)
    return list(f),np.column_stack(list(f.values()))
def evaluate(k,r):
    if scorespath(k,r).exists()or not testpath(k,r).exists() or not modelpath(k,r).exists():return
    d=load(testpath(k,r));w=load(modelpath(k,r))
    s=seed(k,r)
    assert int(d['seed'])==int(w['s'])==s
    b=d['b'];Y=d['Y']
    keys,L=prediction(b,w)
    u=dict(b)
    for j in TENSORS:u[j]=b['fine_'+j]
    kk,H=prediction(u,w)
    assert keys==kk and np.isfinite(L).all()and np.isfinite(H).all()
    a=guarded(L,Y);f=guarded(H,Y)
    dump(scorespath(k,r),dict(seed=s,keys=np.array(keys),ll=a,fine=f,raw=L,peak=d['peak'],sec=d['sec']))
def run(what,worker=0,total=1,first=0,last=140):
    if what=='select':return select()
    if what in ('fit','end'):device_settings()
    t=time.perf_counter()
    for i,(k,r)in enumerate(CASES):
        if i%total!=worker or not first<=i<last:continue
        if what=='data':generate(k,r)
        if what in ('fit','end'):fit(k,r)
        if what in ('eval','end'):evaluate(k,r)
        print(what,i,k,r,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
