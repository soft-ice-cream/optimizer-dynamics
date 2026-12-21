"""Calibration of resonant radial and angular response by a shared small neural network."""
from duo_net import *
def basis(y,m):
    # Context never uses the true (hidden) regimes.
    x=y['odd'];e=y['even']
    sr=x[:,:2];st=x[:,2:4];sp=x[:,21:23]
    hr=e[:,:2];ht=e[:,2:4];hp=e[:,36:38]
    stdev=np.sqrt(e[:,11:13]);w=np.array([[-1.,1.]])
    amp0=e[:,15:17];amp1=e[:,17:19];amp=e[:,19:21];sd=e[:,21:23]
    def col(a):
        x=np.atleast_1d(a)
        if x.ndim<=1:x=x[:,None]
        return np.broadcast_to(x,sr.shape)
    odds=lambda a:np.stack([col(c)for c in a],axis=2)
    log=lambda a:np.log(np.maximum(1.e-6,a))
    p=e[:,8:9]
    s=sr+st*(1.-p)+sp*p
    h=hr+ht*(1.-p)+hp*p
    # A normal boundary score approximation at the unknown initial amplitude.
    g1=np.sqrt(.45);g2=np.sqrt(1.85)
    def edge(r):
        d=np.sqrt(stdev**2+.04**2)
        return np.logaddexp(0.,1.5*(g1-r)/d)-np.logaddexp(0.,1.5*(r-g2)/d)
    def response(id,r):
        return w*x[:,id,None]*np.array([[m,1.]])/np.maximum(r,.25)
    init=response(10,amp0);end=response(12,amp1);mean=response(14,amp)
    q=sr/np.sqrt(1.+hr)
    a=st/np.sqrt(1.+ht);b=sp/np.sqrt(1.+hp)
    z=s/np.sqrt(1.+h)
    cross=e[:,38:39]
    O=odds([q,a,b,p*b,(1.-p)*a,z,mean,init,end,edge(amp0)*init,
             edge(amp1)*end,mean*(amp-.5/np.maximum(.25,amp)),x[:,15:17],x[:,17:19],
             sr/np.sqrt(.3+hr),w*x[:,8:9],q[:,::-1],a[:,::-1],b[:,::-1]])
    info=odds([hr,ht,hp,h,hr/(1.+hr),ht/(1.+ht),hp/(1.+hp),np.log1p(h),q*q,z*z,amp1-amp0,1.])
    context=odds([np.log1p(hr),np.log1p(ht),np.log1p(hp),p,e[:,9],log(e[:,10]),
                  log(stdev),log(e[:,13:15]),amp0,amp1,amp,log(sd),amp1-amp0,log(e[:,23:25]),
                  log(e[:,25]),q*q,a*a,b*b,z*z,edge(amp0),edge(amp1),e[:,35],
                  log(stdev[:,::-1]),np.log1p(hr[:,::-1]),np.log1p(hp[:,::-1]),amp[:,::-1],
                  q[:,::-1]**2,z[:,::-1]**2,z*z[:,::-1],q*q[:,::-1],a*a[:,::-1],
                  cross/np.sqrt(np.prod(1.+hp,axis=1,keepdims=True)),w])
    mix=odds([cross,p*cross,z*z[:,::-1],q*q[:,::-1],a*a[:,::-1],b*b[:,::-1],p,1.])
    return context,O,info,mix
def mats(y,m,cfg):
    arrays=[]
    for i,v in enumerate(basis(y,m)):
        name='f'+str(i)
        if name+'m' not in cfg:
            # Share all normalizations between the two modes. Their statistics
            # differ, so the explicit role indicator is retained.
            center=np.median(v,axis=(0,1))if i==0 else np.zeros(v.shape[-1])
            scale=np.sqrt(np.mean((v-center)**2,axis=(0,1))+.001)
            cfg[name+'m']=center;cfg[name+'s']=scale
        v=(v-cfg[name+'m'])/cfg[name+'s']
        arrays.append(np.clip(v,-6.,6.))
    return arrays
def output(x,cfg):
    h,O,E,M=mats(x,int(cfg['m']),cfg)
    for i in range(3):
        h=h@cfg[f'w{i}'].T+cfg[f'b{i}']
        if i<2:h*=expit(h)
    a,b=np.split(h,[O.shape[-1]],axis=2)
    c,e=np.split(b,[E.shape[-1]],axis=2)
    raw=np.column_stack([(a*O).sum(2),(c*E).sum(2)[:,0],(e*M).sum(2).mean(1),(c*E).sum(2)[:,1]])
    cap=float(cfg['cap'])
    return cap*np.tanh(raw/cap)
def prepare(x,limit=24.):
    s=x['s'];h=x['h']
    if limit<=0:return x
    high=np.maximum(np.linalg.eigvalsh(h).max(-1)*AMP**2,np.max(abs(s),-1)*AMP)
    ratio=limit/np.maximum(high,limit)
    return dict(x,s=s*ratio[:,:,None],h=h*ratio[:,:,None,None])
def train(data,key,seed,n=N,steps=160,width=16,lr=.002,wd=.1,cap=3.,nodes=18,bs=128,limit=24.):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    y={k:v[:n]for k,v in data['y'].items()}
    m=int(data['m'])
    cfg=dict(m=m,amp=AMP,tau=float(data['tau']),key=key,n=n,seed=seed,width_hidden=width,steps=steps,
             lr=lr,wd=wd,cap=cap,nodes=nodes,bs=bs,limit=limit)
    tensor=lambda z:torch.tensor(np.ascontiguousarray(z),dtype=torch.float32)
    h,O,E,M=[tensor(a)for a in mats(y,m,cfg)]
    target=tensor(data['label_'+key][:n])
    z,w=grid(nodes)
    phi=poly(z)
    P=tensor(phi.T)
    baseval=base(coeff(prepare(y,limit)),phi)+np.log(w)
    offset=tensor(baseval-logsumexp(baseval,axis=1,keepdims=True))
    # One contextual network predicts coefficients of odd, even and cross-mode responses.
    model=nn.Sequential(nn.Linear(h.shape[-1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
          nn.Linear(width,O.shape[-1]+E.shape[-1]+M.shape[-1]))
    nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.05)
    def pred(i):
        a,b,c=torch.split(model(h[i]),[O.shape[-1],E.shape[-1],M.shape[-1]],dim=-1)
        r=(a*O[i]).sum(2);q=(b*E[i]).sum(2);u=(c*M[i]).sum(2).mean(1,keepdim=True)
        raw=torch.cat([r,q[:,:1],u,q[:,1:]],dim=1)
        return cap*torch.tanh(raw/cap)
    ids=np.random.default_rng(seed+1).integers(n,size=(steps,bs))
    for i in torch.as_tensor(ids):
        opt.zero_grad(set_to_none=True)
        a=pred(i)
        loss=(torch.logsumexp(a@P+offset[i],dim=1)-(a*target[i]).sum(1)).mean()
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step();sch.step()
    for l in range(3):
        cfg[f'w{l}']=model[l*2].weight.detach().numpy().copy()
        cfg[f'b{l}']=model[l*2].bias.detach().numpy().copy()
    with torch.no_grad():r=pred(slice(0,128)).numpy()
    val=output({k:v[:128]for k,v in y.items()},cfg)
    cfg.update(export=float(abs(r-val).max()),unique=len(np.unique(ids)))
    assert cfg['export']<1.e-5
    return cfg
def score(x,theta,cfg,b=None,nodes=22):
    if b is None:b=evaluation(prepare(x,float(cfg['limit'])),theta,nodes=nodes)
    a=output(x,cfg)
    out=[]
    for j in range(0,len(a),256):
        i=slice(j,j+256)
        h=a[i]@b['P'].T+b['lp'][i]+b['logw']
        norm=logsumexp(h,axis=1)
        w=np.exp(h-norm[:,None])
        pos=w[:,:w.shape[1]//2].sum(1)
        val=b['hard'][i]+(a[i]*b['measure'][i]).sum(1)-norm if theta is not None else np.zeros(len(h))
        out.append(np.column_stack([val,AMP*(w@b['t']),pos]))
    return np.concatenate(out)
def dev(worker=0,total=1):
    import torch
    torch.set_num_threads(1)
    rows=[]
    for j,(m,u) in enumerate(DEV):
        if j%total!=worker:continue
        tr=dev_high(m,u)
        te=read_data(m,u,False,True)
        s=int(tr['seed'])+5000
        start=time.perf_counter()
        for limit in (24.,):
            b=evaluation(prepare(te['y'],limit),te['theta'],nodes=14)
            for k,n in [('local4',N),('local',N),('teacher',N),('hard',8192),('rb',8192),('rb',4096),
                        ('heat',N),('hard',4096)]:
                for w,l in [(16,96),(16,180),(16,300),(32,180)]:
                    if k not in ('local4','hard','rb')and l!=180:continue
                    if n==4096 and w!=16:continue
                    t=time.perf_counter()
                    cfg=train(tr,k,s,n=n,width=w,steps=l,limit=limit)
                    fit=time.perf_counter()-t
                    v=score(te['y'],te['theta'],cfg,b=b)
                    r=metrics(v,te['theta'])
                    rows.append(dict(m=m,u=u,key=k,n=n,width=w,steps=l,limit=limit,seconds=fit,**r))
        save(f'duo_shared_{worker}',rows)
        top=sorted([r for r in rows if r['m']==m and r['u']==u],key=lambda z:-z['gain'])[:5]
        print(m,u,round(time.perf_counter()-start,2),[(v['key'],v['n'],v['steps'],v['width'],round(v['gain'],6))for v in top],flush=True)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
