"""Development only. Read pilot simulations and compare student configurations."""
from modalnet_learn import *
from modalnet_data import PILOT,pilot_path
from dataclasses import replace
CASES=range(len(PILOT))
def score(p,a,t):
    return t*(p-a)-.5*(p**2+a**2)
def cases(i,device,full=False):
    data=load(pilot_path(i))
    m=int(data['train']['m']);K=int(data['train']['K']);la=float(data['train']['la'])
    b=la/np.sqrt(K)
    seed=int(data['train']['seed'])+30000
    rows=[]
    def stats(key,v,config,**more):
        s=v.detach().cpu().numpy()
        if not np.isfinite(s).all():raise ArithmeticError('Nonfinite gain')
        n=len(s)
        for j,r in enumerate(s):
            rows.append(dict(i=i,K=K,m=m,la=la,key=key,r=j,gain=np.mean(r),gain0=np.mean(r)/b**2,
                  se=r.std(ddof=1)/np.sqrt(len(r)),ctx=ctx,style=style,
                  fit=config.method,cv=config.cv,pen=config.pen,bound=config.bound,width=config.width,
                  size=config.sample,steps=config.steps,**{k:float(v[j])for k,v in more.items()}))
    null=dict(pre=[0.],post=[0.],a=[0.],u=[0.])
    ctx='base';style='none'
    test=data['test']
    for j,key in enumerate(('old','mix')):
        p=tor(test['pre'][:,j],device).clamp(-1.,1.)
        a=tor(test['post'][:,j],device).clamp(-1.,1.)
        stats(key,score(p,a,tor(test['t'],device))[None,:],Fit(),**null)
    choices=[('static','diff'),('even','balanced')]
    if full:choices.extend([('even','diff'),('static','balanced')])
    for ctx,style in choices:
        v=features(data['train'],device,ctx,style)
        q=features(test,device,ctx,style,train=False)
        for bound in ('off','tanh'):
            p,a=[(b*mapper(q[k].sum(-1),b,bound)[0]).clamp(-1.,1.)for k in('p','a')]
            stats('prior',score(p,a,q['t'])[None,:],Fit(bound=bound),**null)
        setting=Fit()
        keys=[('raw','none'),('rb','none'),('ant','none'),('ant','fit'),('path','none'),('path','fit'),('path','unit')]
        cfgs=[replace(setting,method=k,cv=w)for k,w in keys]
        if full:
            cfgs.extend([replace(z,bound='tanh')for z in cfgs[:-1]])
            cfgs.extend([replace(setting,method=k,cv=w,pen=pen)for k,w in keys[2:-1]for pen in (0.,.5)])
        for cfg in cfgs:
            n=cfg.sample
            items=[index_rows(v,slice(n*j,n*(j+1))) for j in range(8192//n)]
            W,r=train_many(items,b,cfg,[seed+j*2 for j in range(len(items))])
            gain=evaluate_many(W,q,b,cfg)
            a=r.cpu().numpy()
            stats(cfg.method+'_'+cfg.cv,gain,cfg,pre=a[:,0],post=a[:,1],a=a[:,2],u=a[:,3])
    return rows
def dev(worker=0,total=1,device='cpu',full=False):
    rows=[]
    for i in CASES:
        if i%total!=worker:continue
        t=time.perf_counter()
        out=cases(i,device,full)
        rows.extend(out)
        print(i,round(time.perf_counter()-t,2),len(out),flush=True)
        save('modalnet_pilot_'+('more_' if full else '')+str(worker),rows)
if __name__=='__main__':dev(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],len(sys.argv)>4)
