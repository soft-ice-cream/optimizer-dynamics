"""Actual inference and learning cost probes without unused control paths."""
from confirm_fit import *
from angles import basic,original_corr,radial,delta,norm_amp,relative_amp
from learn_eval import forward
def fast(x):
    a,b=x.transpose(2,0,1)
    u,v=unit(a),unit(b)
    nx,ny=norm_amp(a),norm_amp(b)
    ax,ay=relative_amp(a,nx),relative_amp(b,ny)
    env=[np.log(nx[:,0]/ny[:,0]).clip(-4,4)]
    for e in (ax,ay):env.extend([e[:,-1],e[:,-3:].mean(1),e.std(1),np.diff(e).std(1)])
    base=[];slow=[];cov=[];r=[]
    for h in [1,2,4]:
        f,g=delta(u**2,h),delta(v,h)
        base+=basic(f)+basic(g)
        slow+=basic(g*f.conj())
        cov+=original_corr(f,g)
        r+=radial(a,b,h)
    return np.column_stack(env+base+slow+cov+r)
def observed(n,seed):
    p=params(n,seed,False)
    s=levels.low_path(p,*levels.low_independent(p,seed+1,.06),.06,'avg')
    return s+noise(p,seed+2,12)
def scale_cost():
    return ann.center(np.concatenate([fast(observed(512,31100000+j*100)) for j in range(8)]))
def train_data(n,base,mode,method='band'):
    assert mode in ('paired','plain','direct')
    z=[]
    for i in range(0,n,512):
        seed=base+(i//512)*100;k=min(n-i,512)
        if mode=='paired':(x,y),q=data(k,seed,'std',method)
        elif method in ('step','raw'):x,y=levels.sample(k,seed,False,method)
        else:x,y=arrays(k,seed,'std',method)
        d=dict(x=fast(x),y=transform(x,y))
        if mode!='direct':d['base']=real_predict(x,'coarse',.06,True)[0]
        if mode=='paired':
            d.update(f=fast(q['z']),v=score_aux(q))
        z.append(d)
    return join(z)
def train_timed(n,base,mode,seed,ms,task='ridge',method='band',steps=192):
    start=time.perf_counter()
    z=train_data(n,base,mode,method)
    first=time.perf_counter()
    alpha=ALPHA if mode=='paired' else 0.
    if task=='ridge':
        if mode=='direct':w=fit(z,ms,.02,direct=True);l=1.
        else:
            q=loo(z,ms,REG,alpha)
            w=q['w'];l=q['scale']
    else:
        if mode=='direct':
            _,w=ann.train(z['x'],z['y'],steps,seed,ms=ms);l=1.
        else:
            a,b=split(z,n)
            w=train_net(a,ms,seed,steps=steps,alpha=alpha)
            fn=lambda x:out(ann.norm(x,ms),w)
            l=calibrate(b,fn,alpha)
    end=time.perf_counter()
    return w,l,dict(prepare=first-start,learn=end-first,total=end-start)
def check():
    ms=scale_cost()
    e=max(abs(a-b).max() for a,b in zip(ms,scales()))
    for source in ('step','band'):
        a=dataset(592,37000000,'std',source)
        for method in ('paired','plain','direct'):
            b=train_data(592,37000000,method,source)
            e=max(e,max(abs(a[k]-b[k]).max() for k in b))
    assert e<5e-12
    record('timing_check',dict(max_error=e))
    print('same data',e,flush=True)
def calibrate_timing():
    log=[];rng=np.random.default_rng(37000100)
    ms=scales()
    options=[(task,n,m) for task,ns in [('ridge',[256,1024,2048]),('nn',[4096,8192,12288])] for n in ns for m in ['paired','plain','direct']]
    for i in range(6):
        start=time.perf_counter()
        scale_cost()
        dt=time.perf_counter()-start
        if i:log.append(dict(rep=i,task='scale',n=4096,method='no_labels',prepare=dt,learn=0.,total=dt))
        for j in rng.permutation(len(options)):
            task,n,mode=options[j]
            steps=480 if mode=='direct' else 192
            w,l,t=train_timed(n,37100000+i*10000,mode,37190000+i*100,ms,task,steps=steps)
            assert np.isfinite(l)
            if i:log.append(dict(rep=i,task=task,n=n,method=mode,**t))
        print('calibration',i,round(time.perf_counter()-start,2),flush=True)
    save('adapt_prices',log)
def inference():
    ms=scales()
    with np.load(CAL/'8192_paired_0.npz') as f:
        w=[f[f'arr_{i}'] for i in range(6)]
        lam=float(f['scale'])
    net.select('old')
    log=[];rng=np.random.default_rng(37201000)
    for n in [1,512]:
        for i in range(14):
            x=observed(n,37210000+100*i)
            for mode in rng.permutation(['gru','filter24','filter72','paired','direct']):
                t=time.perf_counter()
                if mode=='gru':
                    v,s,_=net.encode_history(x)
                    p=forward(v,s)
                elif mode in ('filter24','filter72'):p=real_predict(x,'coarse' if mode=='filter24' else 'std',.06,True)[0]
                else:
                    p=out(ann.norm(fast(x),ms),w)
                    if mode=='paired':p=real_predict(x,'coarse',.06,True)[0]+lam*p
                elapsed=time.perf_counter()-t
                assert np.isfinite(p).all()
                if i>=3:log.append(dict(n=n,rep=i,mode=mode,seconds=elapsed,unit=elapsed/n))
    save('inference',log)
def report():
    a=table('adapt_prices')
    for n in (256,1024,2048,4096,8192,12288):
        print(n,[(m,round(float(np.median([float(r['total']) for r in a if r['method']==m and r['n']==str(n)])),4)) for m in ('paired','plain','direct')])
    print('scale',np.median([float(r['total']) for r in a if r['method']=='no_labels']))
    b=table('inference')
    for n in [1,512]:
        print(n,[(m,round(1.e6*float(np.median([float(r['unit']) for r in b if r['mode']==m and r['n']==str(n)])),1)) for m in ('gru','direct','filter24','filter72','paired')])
if __name__=='__main__':check();calibrate_timing();inference();report()
