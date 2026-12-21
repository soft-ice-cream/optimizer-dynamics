"""One model at a time. The frozen-EM fit does not construct candidate stencils."""
from phasefast import *
from orbit_harmonic import labelled
from time import perf_counter as tick
from coframe_fit import ridge
METHODS=['ml_plain','ml_clock_microphase','em_plain','em_clock_microphase','ridge']
def prepstep(z,t,e,c,d):
    t0=tick()
    g,a=input_data(z,t,d)
    t1=tick()
    plain=physical(z,t,e,c,d,False)
    Y=stack(plain['end'])
    t2=tick()
    q=physical(z,t,e,c,d,True)
    x,y,v,r=values(a,g,d,q,c)
    x=x-a['offset']
    _,N=micro.corrected(x,r,z,t,e,c,q,d,a)
    raw=moments(x);u=speed(a,d,True);w=endpoint(q['phi'][:,-1],d)
    t3=tick()
    size=max(640,128*int(np.ceil(d.m*d.nu/d.heat)))
    t4=tick()
    alt=[];ll=[]
    for j in range(0,len(t),128):
        idx=slice(j,j+128)
        prob,score0,l=labelled({k:x[idx]for k,x in a.items()},Y[idx],d,0)
        alt.append(score0[:,0]);ll.append(l)
    score0=np.concatenate(alt)
    t5=tick()
    pts=[]
    for j in range(0,len(t),128):
        idx=slice(j,j+128)
        pts.append(light(points({k:x[idx]for k,x in a.items()},Y[idx],d,size,7.5,96)))
    p=join(pts)
    t6=tick()
    err=max(abs(score0-p['score']).max(),abs(np.concatenate(ll)-p['logref']).max())
    assert err<1.e-7
    return dict(feature=t1-t0,sim=t2-t1,control=t3-t2,em=t5-t4,ml=t6-t5),err,dict(
         feature=a['feature'],raw=raw,microphase=N,speed=u,standard=w,score=score0),p
def stages(k,r,n,warm=False):
    s=seed(k,r);d=DESIGNS[k]
    tic=tick()
    z,t=conditions(8192,s)
    samples=[draws(min(n-i,1024),d,s+1+100*(i//1024))for i in range(0,n,1024)]
    random=tick()-tic
    blocks=[]
    for i,(e,c)in enumerate(samples):
        idx=slice(i*1024,i*1024+len(c))
        blocks.append(prepstep(z[idx],t[idx],e,c,d))
    t1=tick()
    a=join([v[2]for v in blocks])
    t2=tick()
    p=join([v[3]for v in blocks])
    t3=tick()
    meta={}
    w=ridge(standard(a['feature'],meta),a['microphase'],.03)
    t4=tick()
    if not warm:
        h=load(dat(k,r))
        for key,v in a.items():
            assert abs(v-h['a' if key in h['a']else 'p'][key][:n]).max()<1.e-7
        assert np.isfinite(w).all() and np.isfinite(p['points']).all()
    return dict(group=k,r=r,n=n,err=max(q[1]for q in blocks),random=random,common=t2-t1,stencil=t3-t2,ridge=t4-t3,
            **{x:sum(u[0][x]for u in blocks)for x in blocks[0][0]})
def cpu(reps=3):
    tic=tick();rows=[]
    for k in 'ABCD':stages(k,0,128,True)
    for r in range(reps):
        cases=[(k,n)for k in 'ABCD'for n in BUDGET]
        np.random.default_rng(3934100000+r).shuffle(cases)
        for k,n in cases:
            q=stages(k,r,n);rows.append(q)
            save('phasefast_times_cpu',rows)
            print(k,r,n,round(tick()-tic,2),round(q['ml']/q['em'],3),flush=True)
def fitting(a,p,k,r,n,kind,device='cuda',warm=False):
    import torch
    em,m=kind.split('_',1);em=em=='em'
    j,pen,shrink=tuneconfig(n,em)[m]
    if warm:j=12
    cfg=choose_cfg(n)
    if em:
        # In this path only scores, speeds, angles and labels are required.
        q={kd:p[kd]for kd in ('standard','speed','score')}
    else:q=p
    torch.cuda.synchronize();t0=tick()
    if not em and m=='plain':
        # Disable all latent score operations; cosine schedule unchanged.
        w=direct_plain(a,q,DESIGNS[k],cfg,seed(k,r)+30000,j,pen,device)
    else:
        it=train_grid(a,q,DESIGNS[k],cfg,[(m,pen)],seed(k,r)+30000,em,device,[j])
        w=next(it)[1][0]
        it.close()
    torch.cuda.synchronize();cost=tick()-t0
    diff=0.
    if not warm:
        ref=load(model(k,r))[name(n,em,m)]
        b={'feature':a['feature'][:512]}
        diff=abs(unscaled(b,w)-unscaled(b,ref)).max()
    return dict(group=k,r=r,n=n,key=kind,step=j,fit=cost,diff=diff)
def direct_plain(a,p,d,cfg,s,j,pen,device):
    it=train_grid(a,p,d,cfg,[('plain',pen)],s,False,device,[j],use_geometry=False)
    ret=next(it)[1][0]
    it.close()
    return ret
def gpu(reps=3):
    import torch
    torch.set_num_threads(1)
    tic=tick()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    rows=[]
    for r in range(reps):
        rng=np.random.default_rng(3934200000+r)
        for k in 'ABCD':
            h=load(dat(k,r))
            a,p=h['a'],h['p']
            block=[(n,m)for n in BUDGET for m in METHODS[:-1]]
            rng.shuffle(block)
            if k=='A'and r==0:
                for m in METHODS[:-1]:fitting(a,p,k,r,2048,m,warm=True)
            for n,m in block:
                q=fitting(a,p,k,r,n,m)
                rows.append(q);save('phasefast_times_cuda',rows)
                print(k,r,n,m,q['step'],round(q['fit'],3),q['diff'],round(tick()-tic,1),flush=True)
def assemble(reps=3):
    a=table('phasefast_times_cpu');c=table('phasefast_times_cuda')
    rows=[];means=[]
    for k in 'ABCD':
        for n in BUDGET:
            for key in METHODS:
                block=[]
                for r in range(reps):
                    choose=lambda p:[u for u in p if u['group']==k and int(u['n'])==n and int(u['r'])==r]
                    u,=choose(a);q={l:float(v)for l,v in u.items()if l!='group'}
                    cost=q['random']+q['feature']+q['common']
                    cost+=q['sim'] if key.endswith('plain')else q['control']
                    if key.startswith('em'):cost+=q['em']
                    if key.startswith('ml'):cost+=q['ml']+q['stencil']
                    if key=='ridge':fit=q['ridge'];err=0.
                    else:
                        w,=[x for x in choose(c)if x['key']==key]
                        fit=float(w['fit']);err=float(w['diff'])
                    block.append(dict(group=k,n=n,key=key,r=r,cpu=cost,fit=fit,total=cost+fit,diff=err))
                rows.extend(block)
                x=[q['total']for q in block]
                means.append(dict(group=k,n=n,key=key,min=min(x),max=max(x),diff=max(q['diff']for q in block),
                           **{z:np.median([q[z]for q in block])for z in ('cpu','fit','total')}))
    save('phasefast_times',rows);save('phasefast_costs',means)
    for k in 'ABCD':print(k,*['%.4g'%q['total']for q in means if q['group']==k])
    print('max model change',max(q['diff']for q in means),'max score',max(float(q['err'])for q in a))
if __name__=='__main__':globals()[sys.argv[1]](*map(int,sys.argv[2:]))
