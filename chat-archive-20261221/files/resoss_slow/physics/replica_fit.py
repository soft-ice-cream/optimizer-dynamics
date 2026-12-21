"""Nested learning curves, identical 512 gradient steps, plus a longer large-data baseline."""
import learn as L
from learn import *
from replica_data import REP,REPS,stage
from evaluate_control import diff_stats,save_table
from study import filehash
import datetime
DEST=WEIGHTS/'replica'
DEST.mkdir(parents=True,exist_ok=True)
TRIALS=[('plain',n) for n in [1024,2048,4096,8192]]+[(k,1024) for k in
        'orbit cv cart step three four fullstep'.split()]+[('long',8192)]
def arrays(key,device):
    with np.load(REP/(key+'.npz')) as f:ds=dict(f)
    h,q=input_arrays(ds)
    inp,rot=build_inputs(h,q,device,'affine')
    y=tensor(pair(complex_of(target(ds))*rot.conj()).astype('f'),device)
    if key.startswith('train'):
        A=unit(h[:1024,[-1],0].astype(complex))**2
        B=unit(h[:1024,[-1],1].astype(complex))
        s=np.stack([A.conj(),B.conj(),A*B.conj()],-1)
        labels={k:tensor(pair(ds[k]*s).astype('f'),device) for k in ds if k!='z'}
        labels['plain']=torch.stack([inp[2],y,cm(y,star(inp[2]))],-2)
        return *inp,y,labels
    return *inp,y
def key(i,mode,n):return f'block{i:02d}_{mode}_{n}'
def train_one(train,dev,i,method,n,device):
    name=key(i,method,n)
    seed=730141+29*i
    torch.manual_seed(seed)
    model=Regressor('affine').to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    steps=4096 if method=='long' else 512
    check=64 if method=='long' else 8
    assert steps%(n//128)==0
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00016)
    x,t,u,y,banks=train
    m=banks['plain' if method=='long' else method]
    assert len(m)>=n and len(x)==8192
    inp=[x,t,u,y,m,banks['plain']]
    st=0;best=1.e9;log=[];a=time.perf_counter()
    for epoch in range(steps//(n//128)):
        for ix in torch.randperm(n,device=device).split(128):
            model.train()
            loss=model.objective(*[v[ix] for v in inp],mode='plain' if method=='long' else method)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sched.step()
            st+=1
            if st%check:continue
            model.eval()
            with torch.no_grad():
                mse=(model(*dev[:3])-dev[-1]).square().sum(-1).mean().item()
            if not np.isfinite(mse):raise FloatingPointError(name)
            log.append((st,mse))
            if mse<best:
                best=mse;optimal=st
                state={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
    assert st==steps and len(log)==64
    cost=time.perf_counter()-a
    print(name,round(best,6),optimal,round(cost,2),flush=True)
    info=dict(arch='affine',n=n,method=method,seed=seed,steps=steps,best=optimal,
              dev=best,seconds=cost,block=i,device=device,params=param_count(model))
    np.savez_compressed(DEST/(name+'.npz'),**state,trace=np.asarray(log))
    (DEST/(name+'.json')).write_text(json.dumps(info,indent=2))
def train_all(device,resume):
    dev=arrays('dev',device)
    for i in range(REPS):
        data=arrays(f'train{i}',device)
        for method,n in TRIALS:
            if resume and (DEST/(key(i,method,n)+'.json')).exists():continue
            train_one(data,dev,i,method,n,device)
def lock():
    root=WEIGHTS.parent
    names=['physics/replication.md','physics/replica_data.py','physics/replica_fit.py','physics/learn.py',
        'physics/generate.py','physics/control.py','physics/orbit.py','physics/step_control.py',
        'audit_control/cartesian.py','audit_control/piecewise.py','features.py']
    for i in range(REPS):
        for method,n in TRIALS:
            for ext in ('json','npz'):names.append('weights/replica/'+key(i,method,n)+'.'+ext)
    hashes={k:filehash(root/k) for k in names}
    file=OUT/'lock_replica.json'
    if file.exists():assert json.loads(file.read_text())['hashes']==hashes
    else:file.write_text(json.dumps(dict(hashes=hashes,created=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    print('frozen',len(names),filehash(file),flush=True)
@torch.inference_mode()
def evaluate(device):
    L.DEST=DEST
    dev=arrays('dev',device)
    results=[];curves=[]
    for tag in ('test','stress'):
        tx,tt,tq,y=arrays(tag,device)
        data={}
        for method,n in TRIALS:
            losses=[]
            for i in range(REPS):
                k=key(i,method,n)
                info=json.loads((DEST/(k+'.json')).read_text())
                net=restore(k,device)
                mse=(net(*dev[:3])-dev[-1]).square().sum(-1).mean().item()
                assert abs(mse-info['dev'])<2.e-5
                p=torch.cat([net(tx[j:j+2048],tt[j:j+2048],tq[j:j+2048]) for j in range(0,len(y),2048)])
                loss=(p-y).square().sum(-1).mean(1).cpu().numpy()
                losses.append(loss)
                curves.append(dict(**info,tag=tag,mse=float(np.mean(loss))))
            data[f'{method}_{n}']=np.asarray(losses)
        np.savez_compressed(OUT/f'replica_{tag}.npz',**data)
        for name,row in data.items():
            delta=diff_stats(row.astype(float)-data['orbit_1024'])
            result=dict(tag=tag,model=name,mse=row.mean(dtype=float),orbit_mse=data['orbit_1024'].mean(dtype=float),
                sd=row.mean(1).std(ddof=1),**delta)
            results.append(result);print(tag,name,*(round(float(result[k]),6) for k in ('mse','gain','lo','hi')),flush=True)
    save_table(OUT/'replica_summary.csv',results)
    save_table(OUT/'replica_runs.csv',curves)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stages',choices=['fit','freeze','holdout','evaluate'],nargs='+')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--device',default=DEVICE)
    a=parser.parse_args()
    for action in a.stages:
        if action=='fit':train_all(a.device,a.resume)
        elif action=='freeze':lock()
        elif action=='holdout':lock();stage('holdout')
        elif action=='evaluate':lock();evaluate(a.device)
