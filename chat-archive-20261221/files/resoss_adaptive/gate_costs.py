"""Standalone costs of each learner, separate from the multi-method sweep."""
from gate_study import *
from phaseop_tangent import _micro
from skew_dev import draws,physical
STUDY=['local_plain','local_slow','local_full','local_anti','local_full_physical']
def mini(z,t,d,s,name):
    # Generate only the inputs for one optimizer, check them against the
    # original combined cache. Dense padding keeps the network code identical.
    e,c=draws(len(t),d,s)
    p=physical(z,t,e,c,d,details=name=='local_slow')
    if name=='local_full_physical':
        key='Xphysical';X=physical_features(z,t,d)
    else:
        g,T,X=slow_features(z,t,d);key='X'
    lam=snap(p['phi'][:,-1],d)
    rot=phasor(-lam[:,None]*d.freq)
    E,V,B=base_state(z,t,d,lam)
    W,u,b=geometry(V,B)
    h=micro(z,t,d,lam)[1]
    K=tens(W,h)
    q=mv(W,stack(p['end']*rot)-E)
    ys=[q];indices=[0]
    if name=='local_anti':
        alt=physical(z,t,-e,c,d,False)
        ys.append(mv(W,stack(alt['end']*rot)-E));indices.append(4)
    elif name!='local_plain':
        if name=='local_slow':
            impulse,R=slow_normal(g,p,c,d)
            indices.append(1)
        else:
            v,a,R=_micro(stack(z),t,e,c,*d.factors,d.h,d.nu,d.detune,d.m)
            impulse=v-a;indices.append(2)
        ys.append(whiten_draw(impulse,R)+u)
        ref=np.random.default_rng(s+1000).normal(size=(len(z),8,4))
        ys.extend((ref+u[:,None]).transpose(1,0,2));indices.extend(range(5,13))
    h=scores(np.stack(ys,axis=1),u,K)
    full=np.zeros((len(z),13,8));full[:,indices]=h-h[:,:,1:2]
    return {key:X,'local':full}
def generate_cost(k,r,n,name):
    s=seed(k,r);d=SPEC[k]
    z,t=conditions(8192,s)
    return join([mini(z[i:i+512],t[i:i+512],d,s+10+i//512,name)for i in range(0,n,512)])
def validated(a,b,n,name):
    cfg,st=setup(n);c=cfg[TRIALS.index(name)]
    i=weights(c,13)!=0
    assert not np.any(a['local'][:,~i])
    X='Xphysical'if c.physical else 'X'
    e=max(abs(a[X]-b[X][:n]).max(),abs(a['local'][:,i]-b['local'][:n,i]).max())
    if e>1.e-7:raise ArithmeticError((name,n,e))
    return e
def cpu():
    start=time.perf_counter()
    for name in STUDY:generate_cost('I',0,512,name)
    rows=[];j=0
    for r in range(3):
        for k in GROUPS:
            b=load(trainpath(k,r))['a']
            for n in (512,8192):
                for name in np.random.default_rng(4120000000+j).permutation(STUDY):
                    tic=time.perf_counter();a=generate_cost(k,r,n,name);sec=time.perf_counter()-tic
                    err=validated(a,b,n,name)
                    rows.append(dict(group=k,r=r,n=n,name=name,elapsed=sec,error=err))
                j+=1
            print(k,r,round(time.perf_counter()-start,2),flush=True)
    save('gate_costs_cpu',rows)
def gpu():
    import torch
    device_settings()
    def benchmark(a,k,r,n,name):
        cfg,h=setup(n);ix=TRIALS.index(name)
        step=h[ix]
        torch.cuda.synchronize()
        start=time.perf_counter()
        j,p=next(trainbank(a,n,[cfg[ix]],seed(k,r)+30000,steps=[step]))
        torch.cuda.synchronize()
        sec=time.perf_counter()-start
        return dict(group=k,r=r,n=n,name=name,steps=step,elapsed=sec,export=p[0]['export'])
    a=load(trainpath('I',0))['a']
    for name in STUDY:benchmark(a,'I',0,512,name)
    start=time.perf_counter()
    rows=[];j=0
    for r in range(3):
        for k in GROUPS:
            a=load(trainpath(k,r))['a']
            for n in (512,8192):
                for name in np.random.default_rng(4120000000+j).permutation(STUDY):
                    rows.append(benchmark(a,k,r,n,name))
                j+=1
            print(k,r,round(time.perf_counter()-start,2),flush=True)
    save('gate_costs_gpu',rows)
def report():
    c=table('gate_costs_cpu');g=table('gate_costs_gpu')
    assert len(c)==len(g)==210
    assert max(float(a['error'])for a in c)<1.e-7
    rows=[]
    for n in (512,8192):
        for name in STUDY:
            idx=lambda u:np.array([float(a['elapsed'])for a in u if a['n']==str(n)and a['name']==name])
            x,y=idx(c),idx(g)
            assert len(x)==len(y)==21
            v=dict(n=n,name=name,generation=x.mean(),fit=y.mean(),total=(x+y).mean(),median=np.median(x+y))
            print(v);rows.append(v)
    save('gate_costs_total',rows)
def globality():
    rows=[]
    for k,r in CASES:
        with np.load(trainpath(k,r),allow_pickle=False)as v:x=v['a__local'][:,0]
        with np.load(modelpath(k,r),allow_pickle=False)as w:
            for n in BUDGET:
                u=w['weights_'+key(n,'local')]
                a=x[:n];z=np.exp(a-a.max(1,keepdims=True))
                D=(z/(z@u)[:,None]).mean(0)
                gap=np.max(D)-1.
                assert abs(D@u-1.)<1.e-9 and u.min()>=0.
                rows.append(dict(group=k,r=r,n=n,objective_gap=gap,
                    min_prob=u.min(),residual=abs(1.-u.sum())))
    save('gate_globality',rows)
    print('largest gap',max(q['objective_gap'] for q in rows))
if __name__=='__main__':dict(cpu=cpu,gpu=gpu,report=report,globality=globality)[sys.argv[1]]()
