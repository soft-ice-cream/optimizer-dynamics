"""Select student training and marginalization settings using development data only."""
from slowpair_fit import *
from slowpair_data import file,PILOT
def configs(n,mode=0):
    sf=Settings(n=n)
    out={'raw':replace(sf,method='raw',cv='none'),'rb':replace(sf,method='rb',cv='none'),
         'crn':replace(sf,cv='none'),'fit':sf,'per':replace(sf,cv='channel'),'unit':replace(sf,cv='unit')}
    if mode==0:
        out.update({k:replace(sf,variant=k)for k in ('partial','clock','duo','iid')})
    if mode==1:
        for k in ['raw','rb','crn','fit']:
            for a in (0.,.5):
                for steps in (80,200):
                    out[k+'_'+str(a)+'_'+str(steps)]=replace(out[k],pen=a,steps=steps)
    return out
def study(i,style='base',dev='cpu',mode=0):
    raw=load(file(i,style))
    d=tensor(raw['train'],dev)
    test=tensor(raw['test'],dev)
    b=float(raw['la'])/np.sqrt(float(raw['K']))
    seed=int(raw['seed'])+2000
    rows=[]
    def insert(name,p,a,stats=None,cfg=None):
        t=test['t']
        gain=t*(p-a)-.5*(p*p+a*a)
        if p.ndim==1:
            gain=gain[None,:]
            stats=np.zeros((1,3))
            cfg=Settings(n=0)
        z=gain.cpu().numpy()
        for j,(v,meta)in enumerate(zip(z,stats)):
            rows.append(dict(i=i,m=int(raw['m']),K=int(raw['K']),la=float(raw['la']),key=name,u=j,
                        n=cfg.n,gain=v.mean(),normal=v.mean()/b**2,se=v.std()/np.sqrt(len(v)),
                        before=float(meta[0]),after=float(meta[1]),alpha=float(meta[2])))
    for j,k in enumerate(('gram','mixture')):
        insert(k,test['pre'][:,j].clamp(-1.,1.),test['post'][:,j].clamp(-1.,1.))
    for k,v in test.items():
        if k.startswith('ext'):insert(k[3:],v[:,0],v[:,1])
    insert('prior',b*test['p'].sum(-1),b*test['q'].sum(-1))
    for n in ((512,2048)if mode!=1 else(2048,)):
        num=min(8,8192//n)
        pool=[subset(d,slice(j*n,j*n+n))for j in range(num)]
        for k,cfg in configs(n,mode).items():
            init=time.perf_counter()
            W,g=train_many(pool,b,cfg,[seed+2*j for j in range(num)])
            p,a=evaluate(test,W,b,cfg)
            expected=forward(raw['test']['p'],raw['test']['c'],numpy_model(W),cfg.cap)
            assert np.max(abs(np.clip(b*expected,-1.,1.)-p[0].cpu().numpy()))<1.e-10
            insert(k,p,a,g.detach().cpu().numpy(),cfg)
    return rows
def pilot(worker,total,style,device,mode):
    arr=[]
    for i in range(len(PILOT)):
        if i%total!=worker:continue
        if not file(i,style).exists():raise FileNotFoundError(file(i,style))
        start=time.perf_counter()
        z=study(i,style,device,mode)
        arr.extend(z)
        save(f'slowpair_pilot_{style}_{mode}_{worker}',arr)
        print(i,len(z),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':pilot(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]))
