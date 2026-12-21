"""Neural study with separate test data per replication and per-parameter variance."""
from slowpair_fit import *
from slowpair_study import path,DESIGNS,REPEAT,MAIN,MECH
def configs():
    sf=Settings(n=2048,steps=80,pen=.5)
    opts={k:replace(sf,method=k,cv='none')for k in ('raw','rb','teacher')}
    opts.update(fit=sf,crn=replace(sf,cv='none'),unit=replace(sf,cv='unit'),per=replace(sf,cv='channel'))
    opts.update({k:replace(sf,variant=k)for k in ('partial','duo','iid')})
    return opts
def stat_at_zero(x,W):
    def slope(p,c,z):
        a,r,u,q=W
        e=torch.tanh(c@a+r)
        e=torch.cat((e,torch.ones_like(e[:,:1])),dim=1)
        return (p*z)[:,:,None]*e[:,None,:]
    v=slope(x['p'],x['c'],x['l'])
    if 'a' in x:v=.5*(v+slope(x['q'],x['h'],x['a']))
    y=v
    if 'g'in x:y=v-.5*(slope(x['g'],x['w'],1.)+slope(x['e'],x['v'],1.))
    return v,y
def initialization(d,b,sf,s,check=False):
    x,_=data(d,b,sf)
    weights=[torch.as_tensor(w,device=d['t'].device,dtype=torch.float64)for w in init(x['p'].shape[1],x['c'].shape[1],sf,s)]
    raw,mod=stat_at_zero(x,weights)
    if check:
        grad=[t.detach().requires_grad_(True)for t in weights]
        obj=loss(x,grad,sf)
        res=0.
        for j in (0,1,5,-1):
            a,r,u,q=torch.autograd.grad(obj[j],grad,retain_graph=True)
            err=torch.cat([u,q],0).T-mod[j]
            res=max(res,a.abs().max().item(),r.abs().max().item(),err.abs().max().item())
        assert res<1.e-9
        return res
    return float(tv(raw)),float(tv(mod))
def outpath(i):return ROOT/'slowpair_cache'/f'weights_{i:02d}.npz'
def study(i,device='cpu',group=6):
    K,m,la=DESIGNS[i];b=la/np.sqrt(K)
    rows=[];export={}
    for j in range(0,REPEAT,group):
        assert REPEAT%group==0
        ids=list(range(j,j+group))
        items=[load(path(i,u))for u in ids]
        for u,z in zip(ids,items):
            assert (int(z['u']),int(z['i']),int(z['seed']))==(u,i,3300000000+1000000*i+20000*u)
        ds=[tensor(z['train'],device)for z in items]
        seeds=[int(z['seed'])+3000 for z in items]
        test={k:torch.as_tensor(np.stack([z['test'][k]for z in items]),device=device)for k in items[0]['test']}
        def add(key,p,a,meta=None,initvals=None):
            p=p.clamp(-1.,1.);a=a.clamp(-1.,1.)
            t=test['t']
            v=t*(p-a)-.5*(p*p+a*a)
            mse=.5*((p-t)**2+(a+t)**2)
            if (mse+v-t*t).abs().max()>2.e-14:raise ArithmeticError
            aux=torch.stack((v.mean(1),mse.mean(1),v.std(1)/np.sqrt(v.shape[1]),
                         .5*((p-t).abs()+(a+t).abs()).mean(1),.5*(p+a).mean(1),
                         .5*((p.abs()>=1.).double()+(a.abs()>=1.).double()).mean(1)),1)
            for k,(gain,risk,se,mae,mean,frac)in enumerate(aux.cpu().numpy()):
                before,after,alpha=meta[k] if meta is not None else (0.,0.,0.)
                prior,post=initvals[k] if initvals is not None else (0.,0.)
                rows.append(dict(i=i,m=m,K=K,la=la,u=ids[k],key=key,gain=gain,mse=risk,se=se,mae=mae,
                    projected=frac,bias=mean,normal=gain/b**2,before=before,after=after,alpha=alpha,
                    neural_before=prior,neural_after=post))
        add('prior',b*test['p'].sum(-1),b*test['q'].sum(-1))
        for k,name in [('mixture','mixture'),('extlarge','large'),('extmid','mid')]:
            add(name,test[k][:,:,0],test[k][:,:,1])
        for key,sf in configs().items():
            vals=[initialization(z,b,sf,s)for z,s in zip(ds,seeds)]
            W,g=train_many(ds,b,sf,seeds)
            p,a=evaluate(test,W,b,sf)
            add(key,p,a,g.detach().cpu().numpy(),vals)
            if j==0:
                for kk,q in numpy_model(W).items():export[key+'_'+kk]=q
            for u,z in enumerate(items):
                ref=forward(z['test']['p'],z['test']['c'],numpy_model(W,u))
                assert np.max(abs(np.clip(b*ref,-1.,1.)-p[u].cpu().numpy()))<1.e-10
    dump(outpath(i),export)
    return rows
def run(worker,total,device='cpu',group=6,start=0,stop=None):
    stop=len(DESIGNS)if stop is None else int(stop)
    for i in range(int(start),stop):
        fn=f'slowpair_fits_{i:02d}'
        if i%int(total)!=int(worker) or (ROOT/(fn+'.csv')).exists():continue
        if not all(path(i,u).exists()for u in range(REPEAT)):continue
        t=time.perf_counter();r=study(i,device,int(group))
        save(fn,r)
        print(i,len(r),round(time.perf_counter()-t,2),flush=True)
def check():
    from slowpair_data import file,PILOT
    rows=[]
    for i,(K,m,la)in enumerate(PILOT):
        d=load(file(i))['train']
        d['teacher']=d['rb']*.8
        z=tensor(d)
        for k,sf in configs().items():
            r=initialization(z,la/np.sqrt(K),sf,3295000000+i*10000,True)
            rows.append(dict(i=i,k=k,err=r))
    print(len(rows),max(a['err']for a in rows))
    save('slowpair_gradient_check',rows)
if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:run(*sys.argv[1:])
