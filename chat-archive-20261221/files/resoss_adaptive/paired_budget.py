"""Warmed CPU wall and process times, balanced order, independent generation by method.

The physical layer uses NumPy + Numba. Training uses PyTorch. Inference uses
exported NumPy weights. Disk I/O, test simulation and JIT compilation are excluded.
"""
from common import *
import ends_models as ed
import slowpair_study as st
from period_store import load
from posterior_gate import AMP
INDEX={'ends':[1,7,14,17],'slowpair':[1,7,11,17]}
TIMED={'ends':['pair','crn','crn4','hard','hard8','rb','rb8','expert'],
       'slowpair':['fit','unit','crn','raw','rb','teacher']}
DEPLOY={'ends':['net','ridge','plug','cheap','direct'],'slowpair':['net','prior','mid','large','mixture']}
def standalone(K,m,la,s,key):
    from gram_engine import simulate_one
    from period_core import draws
    from ends_data import stack
    from ends_feedback import bundle
    from ends_layer import extract
    from ends_audit_local import predict
    tau=la/K
    spec=ed.SPEC['net_'+key]
    n=spec['N'];method=spec['key']
    pair=method in ('pair','crn')
    records=[]
    for j in range(n//(ed.BLOCK*(1+int(pair)))):
        k=s+64*j
        d=draws(ed.BLOCK,K,m,k)
        if method=='pair':
            r=bundle(d,m,tau,np.random.default_rng(k+1),kind='average',cap=1.)
            u=dict(xp=extract(r['p'],m,tau),xa=extract(r['a'],m,tau),mass=r['M'],
                   w=r['w'],wneg=r['wneg'],Tp=r['Tp'],Ta=r['Ta'])
        elif method=='crn':
            z=np.ones(ed.BLOCK)
            y=simulate_one(d,m,z,tau,False,False)[0]
            a=simulate_one(d,m,-z,tau,False,False)[0]
            u=dict(p=extract(y,m,tau),a=extract(a,m,tau),z=z)
        else:
            z=np.where(np.random.default_rng(k+2).random(ed.BLOCK)<.5,1.,-1.)
            y,_,h=simulate_one(d,m,z,tau,False,method=='rb')
            u=dict(U=extract(y,m,tau),Z=z)
            if method=='rb':u['rb']=np.tanh(AMP*(h[:,0]+AMP*z*h[:,1]))
            elif method=='expert':u['expert']=np.tanh(predict(y,m,tau))
            elif method!='hard':raise KeyError(method)
        records.append(u)
    return stack(records)
def deploy(d,models,group,K,m,la,key):
    y=d
    if group=='ends':
        from ends_layer import extract,shortcut
        from ends_audit_local import predict
        tau=la/K
        if key=='plug':return shortcut(y,m,tau)
        if key=='cheap':return predict(y,m,tau,thermal=1,clock=2,sensor=5)
        if key=='direct':return predict(y,m,tau)
        return ed.predict(extract(y,m,tau),models[key+'_pair'])
    from slowpair_data import STYLES
    from slowpair_head import predict,observation
    from mixture_limit import prior_posterior_moments
    if key=='mixture':return prior_posterior_moments(y,m,la/K,estimator='band')[0]/AMP
    if key=='net':
        p,c=observation(y,m,la)
        a,r,u,b=[models['fit_w'+str(j)]for j in range(4)]
        return np.clip((la/np.sqrt(K))*np.sum(p*(1.+np.tanh(np.tanh(c@a+r)@u+b)),1),-1.,1.)
    return predict(y,m,la,**STYLES['base'if key=='prior'else key])
def enter(i,u,group,phase):
    end=group=='ends'
    K,m,la=(ed.SETTINGS if end else st.DESIGNS)[i]
    s=ed.seed(i,u,False)if end else 3300000000+1000000*i+20000*u
    models=load(ed.model_path(i,0 if phase=='deploy'else u))if end else load(ROOT/'slowpair_cache'/f'weights_{i:02d}.npz')
    if phase=='deploy':
        from gram_engine import sample,simulate_one
        d,t=sample(512,K,m,s+16000)
        data=simulate_one(d,m,np.sign(t)if end else t,la/K,False,False)[0]
    else:
        data=ed.gettr(i,u)if end else load(st.path(i,u))['train']
    return K,m,la,s,data,models
def compare(a,b):
    if isinstance(a,dict):return max(compare(w,b[k])for k,w in a.items())
    if isinstance(a,tuple):return max(compare(w,v)for w,v in zip(a,b))
    if isinstance(a, (bool,np.bool_)):return int(a!=b)
    return np.max(abs(a-b))
def time_one(group,phase,i,u,key,ctx):
    K,m,la,s,data,models=ctx;b=la/np.sqrt(K)
    end=group=='ends'
    if end and phase!='deploy':
        cfg=ed.SPEC['net_'+key]
        n=cfg['N']
    elif phase!='deploy':
        n=2048
        if phase=='fit':
            import slowpair_train as sp
            cfg=sp.configs()[key]
            length=n//2 if cfg.method=='ant'else n
            fields=['p','c','t']+(['q','h']if cfg.method=='ant'else [])
            if cfg.cv!='none':fields+=['mp','ma','g','w','e','v']
            if cfg.method in ('rb','teacher'):fields.append(cfg.method)
            packed={z:data[z][:length]for z in fields}
    else:n=len(data)
    start=time.perf_counter();before=time.process_time()
    if phase=='deploy':
        value=deploy(data,models,group,K,m,la,key)
    elif phase=='prepare':
        if end:
            r=standalone(K,m,la,s,key)
        else:
            mode='fit' if key=='unit'else key
            r=st.package(K,m,la,s,mode,1024 if mode in ('crn','fit')else n)
    elif phase=='fit':
        if end:c=ed.train(data,b=b,s=s+6000,**cfg)
        else:W,_=sp.train_many([sp.tensor(packed)],b,cfg,[s+3000])
    else:raise ValueError
    wall=time.perf_counter()-start;cpu=time.process_time()-before
    if phase=='deploy':
        if not np.isfinite(value).all() or value.shape!=(n,):raise ArithmeticError(key)
        err=0.
    elif phase=='prepare':
        if end:
            err=compare(ed.vectors(r,cfg['key'],n),ed.vectors(data,cfg['key'],n))
        else:
            err=max(compare(a,data[k][:len(a)])for k,a in r.items()if k!='rb'or key=='rb')
    elif end:
        d=models['net_'+key]
        err=compare({k:c[k]for k in ('wi','bi','wh','bh','wo','bo')},d)
    elif u==0:
        err=compare(sp.numpy_model(W),{k:models[key+'_'+k]for k in ('w0','w1','w2','w3')})
    else:
        err=0.
    if err>(3.e-5 if phase=='fit'else 1.e-8):raise ArithmeticError((key,i,u,err))
    return dict(group=group,phase=phase,i=i,K=K,m=m,la=la,u=u,key=key,n=n,wall=wall,cpu=cpu,maxdiff=err)
def measure(group,phase,start=0,stop=4):
    if phase=='fit':
        import torch
        torch.set_num_threads(1)
    opts=(DEPLOY if phase=='deploy'else TIMED)[group]
    ready=False
    for i in INDEX[group][int(start):int(stop)]:
        base=f'paired_budget_{group}_{phase}_{i:02d}'
        if (ROOT/(base+'.csv')).exists():continue
        order=np.random.default_rng(3370000000+i).permutation(opts)
        rows=[]
        for u in range(len(opts)):
            ts=time.perf_counter()
            ctx=enter(i,u,group,phase)
            if not ready:
                for k in opts:time_one(group,phase,i,u,k,ctx)
                ready=True
            for k in np.roll(order,u).tolist():rows.append(time_one(group,phase,i,u,k,ctx))
            print(group,phase,i,u,round(time.perf_counter()-ts,3),flush=True)
        save(base,rows)
def report():
    results=[]
    for group,which in INDEX.items():
        for i in which:
            def a(phase,k):
                y=table(f'paired_budget_{group}_{phase}_{i:02d}')
                return [row for row in y if row['key']==k]
            def v(x,key='wall'):return np.array([float(r[key])for r in x])
            def tag(d,role):
                return dict(group=group,role=role,**{k:d[0][k]for k in ('i','K','m','la','key','n')},reps=len(d))
            def add(d,w,cp,x=None):
                q1,r,q3=np.quantile(w,[.25,.5,.75])
                results.append(dict(**tag(d,'train' if x is not None else'infer'),
                    generate=np.median(v(d)) if x is not None else 0.,fit=np.median(v(x))if x is not None else 0.,
                    wall=r,wall_q1=q1,wall_q3=q3,cpu=np.median(cp),us_per_row=r*1.e6/int(d[0]['n'])))
            for k in TIMED[group]:
                d=a('prepare',k);x=a('fit',k)
                assert len(d)==len(x)==len(TIMED[group])
                assert all(q['u']==r['u']and q['n']==r['n'] for q,r in zip(d,x))
                add(d,v(d)+v(x),v(d,'cpu')+v(x,'cpu'),x)
            for k in DEPLOY[group]:
                d=a('deploy',k)
                assert len(d)==len(DEPLOY[group])
                add(d,v(d),v(d,'cpu'))
    save('paired_budget_summary',results)
    print(len(results))
if __name__=='__main__':
    if len(sys.argv)==1:report()
    else:measure(*sys.argv[1:])
