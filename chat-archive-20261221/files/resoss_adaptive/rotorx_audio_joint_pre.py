"""Same observed histories and query-local controls for joint angular prediction."""
from rotorx_audio_joint import *
from rotorx_audio_pre import sample,file,TRAIN,TARGET
import itertools
ARMS=('joint','unwrapped','matched','separate','jitter','frozen_clock','nearest','action','uniform','integrated')
OPTIONS={'joint':('brown',1.,8),'separate':('brown',0.,8),'jitter':('jitter',1.,8),
         'frozen_clock':('frozen',1.,8),'nearest':('brown',1.,1),
         'action':('action',1.,8),'uniform':('uniform',1.,8),'integrated':('integrated',1.,8)}
def filename(name,arm):return CACHE/f'audio_{name}_joint_{arm}.npz'
def inputs(name,trained=False):
    states=load(file(name))
    out=dict(context=states['context'],prior=states['prior'])
    return out
def matched(data,m,designs=DESIGNS):
    hist,query,carrier,sx,sy,tx,ty=data
    # B_t are observed increments. Recover relative angles up to a harmless
    # constant using B_0=0, and read out from the last ratio normalization.
    ratio=char(np.column_stack([np.zeros(len(hist)),np.cumsum(hist[:,::2],axis=1)]))
    ref=carrier*ratio[:,[-1]].conj()
    estimates=[];logs=[];errors=[];computed={}
    for v,q,d,s in designs:
        if (v,d,s)not in computed:
            R=m*m*sensor(v,sx)+sensor(v,sy)
            Q=m*m*sensor(v,tx)+sensor(v,ty)
            computed[v,d,s]=posterior(ratio,ref,R,Q,d,s)
        z,lp,err=computed[v,d,s]
        estimates.append(z);logs.append(np.broadcast_to(lp[:,None],z.shape));errors.append(err)
    return dict(value=np.stack(estimates,axis=2),logp=np.stack(logs,axis=2),error=np.stack(errors,axis=2))
def forecast(hist,ref,m,arm,width=None,designs=DESIGNS):
    data=angular_data(hist,ref,m)
    if arm=='matched':return matched(data,m,designs)
    if arm=='unwrapped':arm='joint'
    k,c,w=OPTIONS[arm]
    values=[]
    for p in designs:
        values.append(solve(data,m,p,kind=k,c=c,width=w if width is None else width,
                        last=1 if arm=='nearest'else None,diagnostics=arm=='joint'))
    return {key:np.stack([u[key]for u in values],axis=2)for key in values[0]}
def summary(d,arm):
    z=d['value'];ok=d['active']
    if np.max(abs(z))>1.00001:raise ArithmeticError
    p=softmax(d['logp'].astype(float),axis=2)
    e=d['error']
    sel=ok
    q=e[sel]
    return dict(arm=arm,records=len(z),evaluated=int(ok.sum()),seconds=float(d['seconds']),
        high=float(q.max()),average=float(q.mean()),large=np.mean(q>.01),
        evidence=np.sum(q*p[sel],axis=2).mean(),selected=q.reshape(-1,len(DESIGNS))[np.arange(q.shape[0]*4),
             p[sel].reshape(-1,len(DESIGNS)).argmax(1)].mean())
def make(name,arm):
    if arm=='unwrapped':arm='joint'
    dest=filename(name,arm)
    if dest.exists():return
    t=time.perf_counter()
    d=sample(name[:-1],int(name[-1]))
    active=(abs(d['hist'])>0).all((1,2))
    obs=np.flatnonzero(active)
    records=[]
    for j in parts(len(obs),384):
        idx=obs[j]
        records.append(forecast(d['hist'][idx],d['ref'][idx],d['m'],arm))
        if len(records)%16==0:print(name,arm,len(records)*384,round(time.perf_counter()-t,2),flush=True)
    out={}
    for k,z in mixed(records).items():
        w=np.zeros((len(active),*z.shape[1:]),dtype='F'if np.iscomplexobj(z)else'f')
        w[active]=z
        out[k]=w
    out.update(active=active,seconds=time.perf_counter()-t)
    assert np.all(out['value'][d['ref']==0]==0.)and np.max(abs(out['value']))<1.00001
    archive(dest,out)
    print(name,arm,len(obs),round(time.perf_counter()-t,2),flush=True)
def fetch(name,arm):
    d=load(filename(name,'joint'if arm=='unwrapped'else arm))
    if arm=='unwrapped':d['value']=d['principal']
    return d
def run(names,arms):
    for arm in arms:
        for name in names:
            make(name,arm)
            row=summary(fetch(name,arm),arm)
            row.update(name=name)
            write(f'audio_joint_summary_{name}_{arm}',[row])
if __name__=='__main__':
    tasks={'train':('dev2','fit2'),'dev':('dev2',),'target':TARGET,'late':TARGET[:6],'old':TARGET[6:]}
    run(tasks[sys.argv[1]],sys.argv[2:]or ARMS)
