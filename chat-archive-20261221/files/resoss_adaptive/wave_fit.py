"""Matched-sampling ablations on the raw waveform. See wave_protocol.md before interpreting."""
from scalar_fit import *
import sensor_physics as sp
from gpu_pacing import cadence,temperature,CoolingPause

BASE=ROOT/'wave_models'
METHODS=('ind','pair','triple','shuffled','ind4','pair4','gn_ind','gn_pair','gn_triple',
         'scaled_pair','scaled_triple','fisher','phys_ind','phys_pair','phys_triple')
STD=np.sqrt(2.*1.15+16.*(.018**2+.018*.16+.16**2)/3.)
def wave_device():
    dev=configure()
    if hasattr(torch.backends.cudnn,'conv') and hasattr(torch.backends.cudnn.conv,'fp32_precision'):
        torch.backends.cudnn.conv.fp32_precision='ieee'
        torch.backends.cuda.matmul.fp32_precision='ieee'
    else:
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    return dev
def specify(method):
    law=method.split('_')[-1].rstrip('4')
    if law in ('fisher','shuffled'):law='triple'
    if law=='ind':law='independent'
    return law,method.startswith('phys_'),6144*(4 if method.endswith('4') else 1)
def new_model(method,device):
    z=Conv(1)
    if method.startswith('gn_'):
        for layer in z.seq:
            for j in (1,4):layer.layer[j]=nn.GroupNorm(8,layer.layer[j].num_features)
    return z.to(device)
def physical(seed,eps,lam,law,dev,total=6144):
    n=total//(3 if law=='triple' else 2)
    def branch(s,signs):
        p=sp.params(n,s,False)
        k=np.random.default_rng(s+8).uniform(.28,.96,n)*np.random.default_rng(s+9).choice([-1.,1.],n)*lam
        g=torch.Generator(device=dev).manual_seed(s+1)
        e=torch.randn((384,4,n),device=dev,dtype=torch.float64,generator=g)
        out=[]
        for sign in signs:
            p['nonlinear'][:]=bool(sign);p['kappa']=sign*k
            y,b=sp.integrate(p,e,eps,dev)
            out.append(sp.observations(y,b,p,s)['raw'])
        return np.stack(out,1)
    if law=='independent':return np.concatenate([branch(seed,[1.]),branch(seed+3000,[0.])],axis=1)
    return branch(seed,[1.,-1.,0.] if law=='triple' else [1.,0.])
def training(Q,method,s,dev,eps,lam,steps=640):
    torch.manual_seed(s)
    g=np.random.default_rng(s)
    law,_,total=specify(method)
    d,y=ss.target(law)
    L=len(d);b=192
    assert Q.shape==(total//L,L,12,16)
    X=torch.as_tensor(Q.reshape(-1,1,192)/STD,dtype=torch.float32,device=dev)
    w,t=[torch.tensor(a,device=dev,dtype=torch.float32) for a in (d,y)]
    z=new_model(method,dev)
    adam=torch.optim.AdamW(z.parameters(),lr=.0015,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(adam,steps,eta_min=5.e-5)
    m=L if method=='shuffled' else 1
    ids=g.integers(0,len(Q),size=(steps,b//L,m))
    index=torch.as_tensor((ids*L+np.arange(L)).reshape(steps,b),device=dev)
    c=.25*lam**2*eps/.06 if method.startswith('scaled_') else 1.
    z.train()
    for nstep,ix in enumerate(index,1):
        adam.zero_grad(set_to_none=True)
        u=z(X[ix]).reshape(-1,L)
        if method=='fisher':
            h=(.5*(u[:,0]+u[:,1])-u[:,2]).mean()/lam**2
            v=u[:,2].var(unbiased=True)+1.e-5
            obj=-(h*h+1.e-6).log()+v.log()+.05*(v+1./v-2.)
        else:
            obj=(F.softplus(-c*t*u)*w).sum(1).mean()/c**2
        obj.backward()
        adam.step();sched.step()
        if nstep%160==0:cadence(dev)
    z.eval()
    with torch.inference_mode():
        yhat=torch.cat([z(x) for x in X.split(2048)]).reshape(-1,L)
        if method=='fisher' and (.5*(yhat[:,0]+yhat[:,1])-yhat[:,2]).mean()<0.:
            z.out.weight.mul_(-1.);z.out.bias.mul_(-1.);yhat=-yhat
        check=yhat.flatten()[:128].cpu().numpy()
        assert torch.isfinite(yhat).all()
    return z,check
def location(name,j,method):return BASE/f'{name}_{j:02d}_{method}.npz'
def loadnet(name,j,method,dev):
    z=new_model(method,dev)
    with np.load(location(name,j,method),allow_pickle=False) as bank:
        z.load_state_dict({k:torch.as_tensor(bank[k],device=dev) for k in bank.files if k not in ('time','device','datadev')})
        dt=bank['time']
    z.eval()
    return z,dt
def train_all():
    best=wave_device();BASE.mkdir(exist_ok=True)
    cadence.can_fallback=True
    stats=[]
    for j in range(REPS):
        for i,(name,eps,lam,n) in enumerate(CFG):
            seed=870000000+1000000*i+30000*j
            memo={}
            for method in np.random.default_rng(seed+66).permutation(METHODS):
                dest=location(name,j,method)
                law,phys,total=key=specify(method)
                if not dest.exists():
                    dev=best
                    if dev=='cuda' and (temperature() or 0)>=81:dev='cpu'
                    datadev=dev if phys else 'numpy'
                    if key not in memo:
                        t=time.perf_counter()
                        x=(physical(seed+12000,eps,lam,law,dev,total) if phys else ss.generate(seed,eps,lam,law,total))
                        memo[key]=(x,time.perf_counter()-t,datadev)
                    q,sim,datadev=memo[key]
                    t=time.perf_counter()
                    try:z,y=training(q,method,seed+10000,dev,eps,lam)
                    except CoolingPause:
                        dev='cpu';t=time.perf_counter()
                        z,y=training(q,method,seed+10000,dev,eps,lam)
                    dt=time.perf_counter()-t
                    np.savez_compressed(dest,time=[sim,dt],device=dev,datadev=datadev,**{k:v.cpu().numpy() for k,v in z.state_dict().items()})
                    tmp,_=loadnet(name,j,method,dev)
                    with torch.inference_mode():
                        a=torch.as_tensor(q.reshape(-1,1,192)[:2048]/STD,device=dev,dtype=torch.float32)
                        assert all(torch.equal(p,tmp.state_dict()[k]) for k,p in z.state_dict().items())
                        assert torch.equal(tmp(a),z(a))
                        assert np.max(np.abs(tmp(a)[:128].cpu().numpy()-y))<2.e-5
                    print(name,j,method,round(sim,2),round(dt,2),dev,cadence.temp,flush=True)
                with np.load(dest,allow_pickle=False) as item:
                    dev=str(item['device']) if 'device' in item else 'cuda'
                    datadev=str(item['datadev']) if 'datadev' in item else ('cuda' if phys else 'numpy')
                z,(ts,dt)=loadnet(name,j,method,'cpu')
                stats.append(dict(case=name,rep=j,method=method,n=total,sim_seconds=ts,train_seconds=dt,
                                  params=sum(v.numel()for v in z.parameters()),device=dev,data_device=datadev))
    save('wave_training',stats)
if __name__=='__main__':train_all()
