"""Fixed paired test of training methods. No fitted observation transform, no future labels in network input."""
import learn as L
from learn import *
from study import filehash
from scipy.stats import t as student
import datetime
CONFIG={
'main':[('affine',256,24,'plain cv clock linear mean marg cross twice orbit orbitmean cart flow step fullstep linstep'),
        ('nonlinear',256,24,'plain cv clock orbit cart'),('stats',256,24,'plain cv clock'),
        ('affine',1024,8,'plain cv clock twice orbit cart')],
'large':[('affine',8192,5,'plain cv orbit cart')],
'extended':[('affine',256,24,'plain cv clock orbit cart flow step three four fullstep mean twice')]}
def lock(group,create):
    root=WEIGHTS.parent
    paths=['physics/'+f for f in ('learn.py','control.py','orbit.py','step_control.py','evaluate_control.py',
                                    'generate.py','control_plan.md','learn_plan.md')]
    paths+=['audit_control/'+f for f in ('cartesian.py','deterministic.py','piecewise.py')]
    paths+=['features.py','projection.py','nets.py','confirmation.md']
    epochs=192 if group=='extended' else 64
    L.DEST=WEIGHTS/('control192' if epochs!=64 else 'control')
    for arch,n,r,methods in CONFIG[group]:
        for rep in range(r):
            for method in methods.split():
                name=label(arch,n,rep,method)
                info=json.loads((L.DEST/f'{name}.json').read_text())
                assert info['epochs']==epochs and info['bs']==128 and info['lr']==.004
                assert info['n']==n and info['method']==method and info['rep']==rep
                paths.extend([f'weights/{L.DEST.name}/{name}.{ext}' for ext in ('json','npz')])
    hashes={p:filehash(root/p) for p in paths}
    manifest=OUT/f'lock_control_{group}.json'
    if manifest.exists() or not create:
        prev=json.loads(manifest.read_text())['hashes']
        if hashes!=prev:raise ValueError([k for k in hashes if hashes[k]!=prev.get(k)])
    else:
        manifest.write_text(json.dumps(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            hashes=hashes,training=CONFIG[group]),indent=2))
    print(group,len(paths),'files match',filehash(manifest),flush=True)
@torch.inference_mode()
def infer(net,inp,y):
    acc=[]
    for i in range(0,len(y),2048):
        pred=net(*[s[i:i+2048] for s in inp])
        acc.append((pred-y[i:i+2048]).square().sum(-1))
    return torch.cat(acc,0).cpu().numpy()
def run(group,device,resume):
    for tag in ('test','stress'):
        with np.load(WORK/f'hidden_{tag}.npz') as f:
            masks=dict(shared=f['shared'],nonlinear=f['nonlinear'])
        for arch,n,reps,methods in CONFIG[group]:
            file=OUT/f'control_{group}_{tag}_{arch}_{n}.npz'
            if resume and file.exists():continue
            vx,vt,vq,vy=eval_data(arch,'dev',device)
            x,t,q,y=eval_data(arch,tag,device)
            scores=dict(methods=np.array(methods.split()),**masks)
            for method in methods.split():
                risks=[];heads=[]
                for rep in range(reps):
                    key=label(arch,n,rep,method)
                    net=restore(key,device)
                    val=(net(vx,vt,vq)-vy).square().sum(-1).mean().item()
                    assert abs(val-json.loads((L.DEST/f'{key}.json').read_text())['dev'])<4.e-5
                    loss=infer(net,(x,t,q),y)
                    risks.append(loss.mean(1))
                    heads.append(loss.mean(0,dtype=float))
                scores['loss_'+method]=np.asarray(risks,'f')
                scores['lag_'+method]=np.asarray(heads)
                print(tag,arch,n,method,round(float(np.mean(risks)),6),flush=True)
            np.savez_compressed(file,**scores)
def diff_stats(delta):
    r,m=delta.shape
    per=delta.mean(1)
    a=np.var(per,ddof=1)/r
    b=np.var(delta.mean(0),ddof=1)/m
    # Conservative crossed standard error, counts training-test interaction twice.
    nu=(a+b)**2/(a*a/(r-1)+b*b/(m-1)) if a+b>0 else r-1
    margin=student.ppf(.975,nu)*np.sqrt(a+b)
    return dict(gain=delta.mean(),lo=delta.mean()-margin,hi=delta.mean()+margin,wins=int((per>0).sum()),
                se_train=np.sqrt(a),se_test=np.sqrt(b))
def save_table(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def stats(group):
    rows=[];pairs=[];sub=[];blocks=[]
    for tag in ('test','stress'):
        for arch,n,reps,methods in CONFIG[group]:
            with np.load(OUT/f'control_{group}_{tag}_{arch}_{n}.npz') as f:d=dict(f)
            losses={m:d['loss_'+m].astype('d') for m in methods.split()}
            when=d['shared'].astype(int)*2+d['nonlinear'].astype(int)
            for key,x in losses.items():
                info=dict(tag=tag,arch=arch,n=n,reps=reps,method=key)
                base=losses['plain']
                gain=diff_stats(base-x)
                row=dict(**info,mse=x.mean(),sd_runs=x.mean(1).std(ddof=1),
                       percent=100*(1-x.mean()/base.mean()),**gain,
                       **dict(zip(['h1','h2','h4','h8'],d['lag_'+key].mean(0))))
                rows.append(row)
                for i,v in enumerate(x.mean(1)):
                    blocks.append(dict(**info,rep=i,mse=v,improvement=base[i].mean()-v))
                for j in range(4):
                    m=when==j
                    sub.append(dict(**info,shared=j//2,coupled=j%2,count=m.sum(),
                                  mse=x[:,m].mean(),**diff_stats(base[:,m]-x[:,m])))
                for alt,v in losses.items():
                    if alt==key:continue
                    pairs.append(dict(**info,baseline=alt,mse=x.mean(),ref=v.mean(),**diff_stats(v-x)))
    for suffix,content in [('summary',rows),('contrasts',pairs),('subgroups',sub),('runs',blocks)]:
        save_table(OUT/f'training_{group}_{suffix}.csv',content)
    for r in rows:
        if r['tag']=='test':print('{arch:10} {n:4} {method:10} {mse:.6f} {percent:+6.2f}% gains {lo:+.5f} {hi:+.5f} wins {wins:2}'.format(**r))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('groups',nargs='+',choices=list(CONFIG))
    p.add_argument('--lock',action='store_true')
    p.add_argument('--device',default=DEVICE)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stats-only',action='store_true')
    a=p.parse_args()
    for group in a.groups:
        if not a.stats_only:
            lock(group,a.lock)
            run(group,a.device,a.resume)
        stats(group)
