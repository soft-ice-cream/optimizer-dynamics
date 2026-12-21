"""Recheck finite winding error in two frozen acoustic readouts, all late notes."""
from rotorx_audio_joint_train import *
from rotorx_audio_report import units
TOL=1.e-9
def more(data,m,design,arm):
    if arm=='joint':
        result=solve(data,m,design,width=96,turns=4)
        return result['value'],result['error']
    if arm!='matched':raise KeyError
    hist,query,carrier,sx,sy,tx,ty=data
    v,q,d,s=design
    r=char(np.column_stack([np.zeros(len(hist)),np.cumsum(hist[:,::2],axis=1)]))
    ref=carrier*r[:,[-1]].conj()
    R=m*m*sensor(v,sx)+sensor(v,sy)
    Q=m*m*sensor(v,tx)+sensor(v,ty)
    z,_,e=posterior(r,ref,R,Q,d,s,width=96,turns=4)
    return z,e
def compute(name,arm):
    obs=sample(name[:-1],int(name[-1]))
    old=fetch(name,arm)
    d=compose(inputs(name),old)
    z,w=map(np.stack,zip(*[direct(d,load(param(arm,s)),True)for s in SEEDS]))
    w=w[...,20:-1]
    x=old['value'].astype(complex)
    e=old['error'].astype(float)
    assert x.shape==e.shape==w.shape[1:]
    high=np.max(w,axis=0)
    new=x.copy();limit=e.copy()
    count=0;checked=0;violation=0.
    for j,p in enumerate(DESIGNS):
        idx=np.flatnonzero(np.max((high*e)[...,j],axis=1)>TOL)
        assert np.all(old['active'][idx])
        for sl in parts(len(idx),192):
            k=idx[sl]
            u=angular_data(obs['hist'][k],obs['ref'][k],obs['m'])
            a,b=more(u,obs['m'],p,arm)
            delta=abs(a-x[k,:,j])
            violation=max(violation,np.max(delta-e[k,:,j]-b))
            # Preserve the tighter certified bound candidatewise only for
            # auditing. The actual replay uses all recomputed values.
            new[k,:,j]=a
            limit[k,:,j]=np.minimum(b,delta+e[k,:,j]+2.e-7)
        count+=len(idx)
        checked+=int(np.count_nonzero(old['active']))
    if violation>1.e-6:raise ArithmeticError(violation)
    pred=z+np.sum(w*(new-x),axis=3)
    before=np.sum(w*e,axis=3)+2.e-7
    after=np.sum(w*limit,axis=3)+2.e-7
    replay,repeat=map(np.stack,zip(*[direct(dict(d,dynamic=new),load(param(arm,s)),True)for s in SEEDS]))
    assert np.max(abs(replay-pred))<=2.e-7
    assert np.array_equal(w,repeat[...,20:-1])
    assert np.max(abs(pred-z)-before-after)<1.e-6
    return dict(old=z,new=pred,old_error=before,new_error=after,
           checked=checked,count=count,violation=violation)
def trial(name):
    dest=SAVE/f'audio_wide_{name}.npz'
    if dest.exists():return
    body={}
    for arm in ('joint','matched'):
        t=time.perf_counter()
        u=compute(name,arm)
        for k,v in u.items():body[arm+'_'+k]=v
        body[arm+'_seconds']=time.perf_counter()-t
        print(name,arm,u['count'],u['checked'],round(body[arm+'_seconds'],2),flush=True)
    # Compare with the original score archive only after both replays.
    d=sample(name[:-1],int(name[-1]),True)
    record=load(SAVE/f'audio_{name}.npz')
    assert np.array_equal(d['note'],record['records'])
    y=d['target']
    out=dict(records=record['records'],ids=d['ids'])
    for arm in ('joint','matched'):
        def take(k):return body.pop(arm+'_'+k)
        a=take('old');b=take('new')
        prev=record['risk_P_'+arm]
        if not np.array_equal((abs(a-y)**2).astype('f'),prev):raise ArithmeticError('archive mismatch')
        body[arm+'_risk']=abs(b-y)**2
        body[arm+'_distance']=abs(a-b)
        for k,z in [('old',a),('new',b)]:
            # Triangle inequality yields a conservative risk interval.
            limit=take(k+'_error')
            err=abs(z-y)
            hi=np.minimum(2.,err+limit)**2-err**2
            lo=err**2-np.maximum(0.,err-limit)**2
            body[arm+'_'+k+'_risk_limit']=np.maximum(hi,lo)
            body[arm+'_'+k+'_limit']=limit
    archive(dest,dict(**body,**out),True)
def report():
    table=[];gaps=[]
    for name in TARGET[:6]:
        f=SAVE/f'audio_wide_{name}.npz'
        if not f.exists():continue
        d=load(SAVE/f'audio_{name}.npz');r=load(f)
        assert np.array_equal(d['ids'],r['ids'])and np.array_equal(d['records'],r['records'])
        mean=lambda p:units(d,p.mean(0,dtype=float))[2]['mean']
        a={};b={}
        for k in ('joint','matched'):
            old=d['risk_P_'+k];new=r[k+'_risk'];diff=r[k+'_distance']
            a[k]=mean(old);b[k]=mean(new)
            values=dict(name=name,key=k,observed=int(r[k+'_checked']),refined=int(r[k+'_count']),
              seconds=float(r[k+'_seconds']),violation=float(r[k+'_violation']),
              old=a[k].mean(),new=b[k].mean(),change=(b[k]-a[k]).mean(),
              absolute=mean(abs(new-old)).mean(),rms=np.sqrt(mean(diff**2).mean()),high=diff.max())
            for s in ('old_limit','new_limit','old_risk_limit','new_risk_limit'):
                values[s]=mean(r[k+'_'+s]).mean()
            table.append(values)
        prev=a['matched']-a['joint'];gap=b['matched']-b['joint']
        summary=dict(name=name,n=len(gap),old=prev.mean(),new=gap.mean(),wins=int(np.sum(gap>0.)),
                   change=(gap-prev).mean(),absolute=abs(gap-prev).mean(),high=abs(gap-prev).max())
        gaps.append(summary)
        print(summary,flush=True)
    write('audio_wide_replay',table);write('audio_wide_gap',gaps)
if __name__=='__main__':
    for name in sys.argv[1:]or TARGET[:6]:trial(name)
    report()
