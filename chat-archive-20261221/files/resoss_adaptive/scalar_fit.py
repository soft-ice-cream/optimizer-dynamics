"""Train and freeze the waveform, Fourier and physics-based networks before physical tests."""
from sensor_network import *
from orbit_test import SETTINGS
CFG=[(name,eps,lam,n//4) for name,eps,lam,n in SETTINGS]
REPS=8
INPUTS=('ratio','wave','dft')
LAWS=('independent','pair','triple')
DST=ROOT/'scalar_models'
def path(name,j,law):return DST/f'{name}_{j:02d}_{law}.npz'
def save_group(file,models,dt,dev):
    bank={'elapsed':json.dumps(dt),'device':dev}
    for k,(z,m,s) in models.items():
        bank[k+'__mu']=m
        bank[k+'__sd']=s
        bank.update({k+'__state__'+key:v.detach().cpu().numpy() for key,v in z.state_dict().items()})
    np.savez_compressed(file,**bank)
def restore(file,dev):
    with np.load(file,allow_pickle=False) as d:
        models={}
        for k in INPUTS:
            mu=d[k+'__mu'];sd=d[k+'__sd']
            net=init(k,len(mu),dev)
            state={key[len(k)+9:]:torch.as_tensor(d[key],device=dev) for key in d.files if key.startswith(k+'__state__')}
            net.load_state_dict(state,strict=True);net.eval()
            models[k]=net,mu,sd
        dt=json.loads(str(d['elapsed']))
        return models,dt
def configure():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    return 'cuda' if torch.cuda.is_available() else 'cpu'
def run():
    dev=configure()
    verify(dev)
    DST.mkdir(exist_ok=True)
    info=dict(device=dev,torch=str(torch.__version__),gpu=torch.cuda.get_device_name() if dev=='cuda' else None,
              cudnn=str(torch.backends.cudnn.version()),deterministic_cudnn=True)
    record('scalar_device',info)
    records=[]
    for j in range(REPS):
        for i,(name,eps,lam,n) in enumerate(CFG):
            seed=790000000+1000000*i+30000*j
            g=np.random.default_rng(seed+66)
            for law in g.permutation(LAWS):
                dest=path(name,j,law)
                if not dest.exists():
                    start=time.perf_counter()
                    y=ss.generate(seed,eps,lam,law)
                    x=y.reshape(-1,12,16)
                    assert len(x)==6144
                    f=inputs(x,eps,lam)
                    dt={'sim_features':time.perf_counter()-start}
                    models={}
                    for k in g.permutation(INPUTS):
                        t=time.perf_counter()
                        model=train(f[k],k,law,seed+10000,dev)
                        pred=predict(f[k][:128],model)
                        assert np.isfinite(pred).all()
                        dt[str(k)]=time.perf_counter()-t
                        models[k]=model
                    save_group(dest,models,dt,dev)
                    rec,_=restore(dest,dev)
                    for k,z in models.items():
                        assert np.allclose(predict(f[k][:128],z),predict(f[k][:128],rec[k]),atol=1.e-7)
                    print(name,j,law,round(time.perf_counter()-start,1),flush=True)
                m,dt=restore(dest,dev)
                for k in INPUTS:
                    records.append(dict(case=name,rep=j,law=law,key=k,elapsed=dt[k],sim_features=dt['sim_features'],
                        params=sum(v.numel() for v in m[k][0].parameters()),steps=128 if k=='ratio' else 640))
    save('scalar_training',records)
if __name__=='__main__':run()
