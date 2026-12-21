"""Selected wider winding trees, leakage checks and gate replay for late notes."""
from rotorx_audio_joint_train import *
from rotorx_audio_filter import relative,noise,GRID
def enlarge(x,r,m):
    data=angular_data(x,r,m)
    values=[]
    for p in DESIGNS:values.append(solve(data,m,p,width=96,turns=4))
    joined={k:np.stack([a[k]for a in values],axis=2)for k in ('value','error')}
    ratio,ref,a,b=relative(x,r,m)
    out=[]
    for v,d,s in GRID:
        q,_,e=posterior(ratio,ref,noise(v,a),noise(v,b),d,s,width=96,turns=4)
        out.append((q,e))
    return dict(P=np.stack([joined['value'],joined['error']],axis=-1),
                A=np.stack([np.stack([q[0]for q in out],axis=2),np.stack([q[1]for q in out],axis=2)],axis=-1))
def trial(name,j):
    seed=2313100000+j
    rng=np.random.default_rng(seed)
    d=sample(name[:-1],int(name[-1]))
    select=[]
    for group in np.unique(d['ids']):
        active=(d['ids']==group)&np.all(abs(d['hist'])>0.,axis=(1,2))
        indices=np.flatnonzero(active)
        if not len(indices):continue
        select.extend(rng.choice(indices,max(1,int(np.ceil(len(indices)/40.))),replace=False))
    idx=np.sort(select)
    core=load(file(name));head={k:v[idx]for k,v in core.items()}
    old={'P':fetch(name,'joint'),'A':dict(value=core['dynamic'],error=core['dynamic_error'])}
    old={label:{s:z[s][idx]for s in ('value','error')}for label,z in old.items()}
    x=d['hist'][idx];r=d['ref'][idx]
    records=mixed([enlarge(x[sl],r[sl],d['m'])for sl in parts(len(x),96)])
    q=r.copy();q[:,1:]=rng.normal(size=q[:,1:].shape)
    modified=forecast(x,q,d['m'],'joint')
    leak=np.max(abs(modified['value'][:,0]-old['P']['value'][:,0]))
    if leak>1.e-6:raise ArithmeticError(leak)
    forecasts={};stats={}
    for tag,new in records.items():
        value=new[...,0];limit=new[...,1].real
        delta=abs(value-old[tag]['value'])
        violation=np.max(delta-old[tag]['error']-limit)
        if violation>1.e-6:raise ArithmeticError(violation)
        models=[load(param('joint',s)if tag=='P'else parameters('dynamic',s))for s in SEEDS]
        def gate(v):
            z=dict(head);z['dynamic']=v
            return np.stack([direct(z,k)for k in models])
        a,b=gate(old[tag]['value']),gate(value)
        forecasts[tag]=(a,b)
        stats[tag]=dict(seed=seed,key=tag,records=len(idx),leak=leak,rms=np.sqrt(np.mean(delta**2)),
            high=delta.max(),limit_old=old[tag]['error'].mean(),limit_new=limit.mean(),
            violation=violation,neural=np.sqrt(np.mean(abs(a-b)**2)),max_neural=abs(a-b).max())
    y=sample(name[:-1],int(name[-1]),True)['target'][idx]
    rows=[]
    for tag,(a,b)in forecasts.items():
        x0=abs(a-y)**2;x1=abs(b-y)**2
        rows.append(dict(name=name,**stats[tag],risk=x0.mean(),risk_new=x1.mean(),
                       change=(x1-x0).mean(),absolute=abs(x1-x0).mean()))
        print(name,tag,round(rows[-1]['neural'],6),round(rows[-1]['change'],6),flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for j,name in enumerate(TARGET[:6]):rows.extend(trial(name,j))
    write('audio_sensitivity',rows)
