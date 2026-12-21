"""Separated, warmed single-model costs for the transition density study.

The optimizer is run on each label alone. Preparatory costs are measured
in timed stages, with no disk serialization and precomputed design grids.
Python 3.13 + NumPy/Numba for simulation, conda + torch for optimization.
"""
from phaseform import *
from time import perf_counter as tick
COSTS=['plain','along_microphase','project_microphase','clock_full','clock_microphase','joint','ridge']

def batch_prep(z,t,e,c,d):
    tic=tick();g,a=input_data(z,t,d)
    t1=tick()
    plain=physical(z,t,e,c,d,False)
    t2=tick()
    q=physical(z,t,e,c,d,True)
    t3=tick()
    x,y,v,r=values(a,g,d,q,c)
    x=x-a['offset']
    raw=moments(x);full=correction(x,y)
    t4=tick()
    L,N=micro.corrected(x,r,z,t,e,c,q,d,a)
    t5=tick()
    Y=stack(q['end'])
    size=95 if 0.<d.nu<.05 else max(640,128*int(np.ceil(d.m*d.nu/d.heat)))
    pts=[]
    for j in range(0,len(z),128):
        idx=slice(j,j+128)
        pts.append(light(points({k:v[idx]for k,v in a.items()},Y[idx],d,size,7.5,96)))
    p=join(pts)
    t6=tick()
    p.update(speed=speed(a,d,True),standard=endpoint(q['phi'][:,-1],d),end=Y)
    t7=tick()
    assert abs(plain['end']-q['end']).max()<1.e-10
    return dict(feature=t1-tic,sim=t2-t1,details=t3-t2,covar=t4-t3,micro=t5-t4,points=t6-t5,speed=t7-t6),dict(
         raw=raw,feature=a['feature'],full=full,microphase=N),p

def prepare(k,r,n,validate=True):
    d=DESIGNS[k];s=seed(k,r)
    start=tick()
    # Validation reuses the exact 8192-draw prefixes of the locked experiment.
    # Both budgets are charged for drawing all 8192 conditions, never for extra paths.
    z,t=(h[:n] for h in conditions(max(BUDGET),s))
    draws0=[draws(min(n-j,1024),d,s+1+100*(j//1024))for j in range(0,n,1024)]
    random=tick()-start
    stages=[]
    for l,(e,c)in enumerate(draws0):
        idx=slice(1024*l,1024*(l+1))
        stages.append(batch_prep(z[idx],t[idx],e,c,d))
    raw={key:sum(q[key]for q,_,_ in stages)for key in stages[0][0]}
    t0=tick()
    a=join([v for _,v,_ in stages])
    t1=tick()
    p=join([u for _,_,u in stages])
    t2=tick()
    fit_ridge(a,{'feature':a['feature'][:1]},n,['microphase'],.03)
    t3=tick()
    if validate:
        ref=load(dataset(k,r))
        for key,v in a.items():assert abs(v-ref['a'][key][:n]).max()<2.e-8
        for key,v in p.items():assert abs(v-ref['p'][key][:n]).max()<2.e-5
    return dict(group=k,r=r,n=n,random=random,assemble_a=t1-t0,assemble_p=t2-t1,ridge=t3-t2,**raw)
def cpu(reps=3):
    rows=[];tic=tick()
    for k in DESIGNS:
        prepare(k,0,256,False)
    print('warm',tick()-tic,flush=True)
    for r in range(reps):
        cases=[(k,n)for k in DESIGNS for n in BUDGET]
        np.random.default_rng(3870000000+r).shuffle(cases)
        for k,n in cases:
            row=prepare(k,r,n)
            rows.append(row);save('phaseform_times_cpu',rows)
            print(k,n,r,round(tick()-tic,1),flush=True)
def optimizer(k,r,a,p,n,key,device='cuda',warm=False):
    import torch
    sync=lambda:torch.cuda.synchronize()if device=='cuda'else None
    cfg=choose_cfg(n);s=seed(k,r)+30000
    if key in ('plain','along_microphase'):cfg=replace(cfg,adaptive=False)
    if warm:cfg=replace(cfg,steps=12)
    sync();tic=tick()
    if key=='joint':
        w,_=fit_joint(a,dict(feature=a['feature'][:256]),Config(n=n,width=64,steps=12 if warm else 480,l2=.2),['microphase'],s,device)
        model=w['microphase']
    else:model=train(a,p,DESIGNS[k],cfg,[key],s,device)[key]
    sync();sec=tick()-tic
    delta=0.
    if not warm:
        u=load(params(k,r))[f'{n}_{key}']
        if key=='joint':f=lambda m:joint_prediction(a['feature'][:512],m)
        else:f=lambda m:unscaled({'feature':a['feature'][:512]},m)
        delta=abs(f(model)-f(u)).max()
    return dict(group=k,r=r,n=n,key=key,device=device,seconds=sec,pred_diff=delta)
def gpu(reps=3,device='cuda'):
    import torch
    torch.set_num_threads(1)
    print(torch.__version__,torch.cuda.get_device_name()if device=='cuda'else device,flush=True)
    rows=[];tic=tick()
    for r in range(reps):
        cases=list(DESIGNS)
        rng=np.random.default_rng(3871000000+r)
        rng.shuffle(cases)
        if r==0:cases=['A']+[k for k in cases if k!='A']
        for k in cases:
            h=load(dataset(k,r));a,p=h['a'],h['p']
            block=[(n,key)for n in BUDGET for key in COSTS if key!='ridge']
            rng.shuffle(block)
            if r==0 and k=='A':
                for key in COSTS[:-1]:optimizer(k,r,a,p,2048,key,device,True)
            for n,key in block:
                row=optimizer(k,r,a,p,n,key,device)
                rows.append(row)
                print(k,n,key,r,round(row['seconds'],3),row['pred_diff'],round(tick()-tic,2),flush=True)
                save('phaseform_times_'+device,rows)
def assemble(reps=3):
    a=table('phaseform_times_cpu');c=table('phaseform_times_cuda')
    rows=[];means=[]
    for k in DESIGNS:
        for n in BUDGET:
            for key in COSTS:
                block=[]
                for r in range(reps):
                    choose=lambda p: [v for v in p if v['group']==k and int(v['n'])==n and int(v['r'])==r]
                    row,=choose(a)
                    q={i:float(v)for i,v in row.items() if i!='group'}
                    base=q['random']+q['feature']+q['assemble_a']
                    prep=q['sim'] if key=='plain'else q['details']+q['covar']
                    if key not in ('plain','clock_full'):prep+=q['micro']
                    if key not in ('joint','ridge'):prep+=q['points']+q['assemble_p']
                    if key.startswith('clock'):prep+=q['speed']
                    err=0.
                    if key=='ridge':cost=q['ridge']
                    else:
                        w,=[x for x in choose(c)if x['key']==key]
                        cost=float(w['seconds']);err=float(w['pred_diff'])
                    block.append(dict(group=k,n=n,key=key,r=r,shared=base,extra=prep,cpu=base+prep,
                                fit=cost,total=base+prep+cost,err=err))
                rows.extend(block)
                x=[q['total']for q in block]
                means.append(dict(group=k,n=n,key=key,lo=min(x),hi=max(x),
                     err=max(q['err']for q in block),**{z:np.median([q[z]for q in block])for z in ('cpu','fit','total')}))
    save('phaseform_times',rows);save('phaseform_costs',means)
    for k in DESIGNS:
        print(k,*[f"{q['total']:.3g}"for q in means if q['group']==k])
    print('max prediction difference',max(r['err']for r in means))
if __name__=='__main__':
    globals()[sys.argv[1]](*map(int,sys.argv[2:]))
