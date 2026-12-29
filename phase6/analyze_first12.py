"""Offline analysis only. Run from the project root with python -B -m phase6.analyze_first12."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'/'first12'
SEEDS = [7501, 7502]
LR = [.001, .003]
METHODS = ['Cold-AdamW', 'Warm225-AdamW', 'RAdam']
GROUPS = ['embed_tokens', 'patch_embed', 'attn', 'mlp', 'norm_head']
STEPS = [32,225,675,2250,6750]
T = np.arange(1,6751)
PROBE = (T<=225) | (T%5==0)
KEYS = list(itertools.product(SEEDS,LR,METHODS))

def write(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def load():
    manifest, vals, states, nu, loss = [], [], [], [], []
    for seed,lr,method in KEYS:
        p = HERE/'records'/'fit'/f'{seed}_{method}_{lr:g}.json'
        buf = p.read_bytes()
        rec = json.loads(buf)
        assert (rec['seed'],rec['eta_max'],rec['method'])==(seed,lr,method)
        assert rec['bad'] is None and rec['steps']==6750
        traj=rec['trajectory']
        assert [r['step'] for r in traj]==T.tolist()
        assert [r['step'] for r in rec['val']]==STEPS
        assert all(set(r['groups'])==set(GROUPS) for r in traj)
        states.append(np.array([[r['groups'][g] for g in GROUPS] for r in traj]))
        nu.append(np.array([r['nu'] for r in traj],float))
        loss.append(np.array([r['loss'] for r in traj],float))
        assert np.array_equal([r['nu'] is not None for r in traj],PROBE)
        vals.append([[v['ce'],v['acc']] for v in rec['val']])
        manifest.append(dict(file=p.name,sha256=hashlib.sha256(buf).hexdigest(),seconds=rec['runtime_s'],
                             steps=len(traj),probes=int(PROBE.sum()),checkpoints=len(rec['val'])))
    vals, states, nu, loss = map(np.stack,(vals,states,nu,loss))
    assert states.shape==(12,6750,5,3)
    assert all(np.isfinite(x).all() for x in [vals,states,nu[:,PROBE],loss])
    assert (vals[:,:,0]>=0).all() and ((0<=vals[:,:,1])&(vals[:,:,1]<=1)).all()
    assert np.max(np.abs(vals[:,:,1]*5000-np.rint(vals[:,:,1]*5000)))<1e-9
    assert all(np.ptp(x)==0 for x in loss[:,0].reshape(2,6))
    write('manifest',manifest)
    print('Audited',len(manifest),loss.size,nu[:,PROBE].size,vals.shape,'runtime hours',sum(x['seconds'] for x in manifest)/3600)
    return vals,states,nu,loss

def summarize(vals,states,nu,loss):
    metrics, dist = [], []
    for seed, lr, method in itertools.product(SEEDS+['mean'], LR, METHODS):
        ix=[i for i,(s,l,m) in enumerate(KEYS) if l==lr and m==method and seed in (s,'mean')]
        for t,(ce,acc) in zip(STEPS,vals[ix].mean(0)):
            metrics.append(dict(seed=seed,lr=lr,method=method,step=t,ce=ce,acc_pct=100*acc))
    write('milestones',metrics)
    def quant(key,signal,g,x):
        q=np.quantile(x,[0,.05,.5,.95,.99,1])
        dist.append(dict(**key,signal=signal,group=g,n=x.size,**dict(zip(['min','p05','p50','p95','p99','max'],q)),
                         count_gt_half=int((x>.5).sum()) if signal=='nu' else ''))
    for seed,lr,method in itertools.product(SEEDS+['all'],LR+['all'],METHODS+['all']):
        ix=[i for i,(s,l,m) in enumerate(KEYS) if seed in (s,'all') and lr in (l,'all') and method in (m,'all')]
        for window,mask in [('all',T>0),('startup',T<=225),('tail',T>225),('every5',T%5==0)]:
            key=dict(seed=seed,lr=lr,method=method,window=window)
            for j,g in enumerate(GROUPS):
                for k,signal in enumerate(['chi_proxy','r_proxy','cos_proxy']):
                    quant(key,signal,g,states[ix][:,mask,j,k])
            quant(key,'nu','global',nu[ix][:,mask&PROBE])
    write('distributions',dist)
    early=[]
    for i,(s,l,m) in enumerate(KEYS):
        for t in (1,2,3,4,5,6,32,225):
            a=states[i,t-1]
            early.append(dict(seed=s,lr=l,method=m,step=t,loss_before=loss[i,t-1],nu=nu[i,t-1],
                              r_max=a[:,1].max(),group_max=GROUPS[a[:,1].argmax()],min_cos=a[:,2].min()))
    write('startup',early)

def auc(labels,score):
    n=int(labels.sum())
    if not 0<n<len(labels):
        return ''
    return (rankdata(score)[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n))

def features(states):
    chi,r,c=np.moveaxis(states,-1,0)
    k=(1-.999**T)/.001
    rho=1999-2*T*(.999**T)/(1-.999**T)
    rect=np.zeros_like(k)
    h=rho>5
    rect[h]=np.sqrt((rho[h]-4)*(rho[h]-2)*1999/(1995*1997*rho[h]))
    def tile(x):
        return np.broadcast_to(x,chi.shape[:2])
    time=np.stack([tile(np.log(T)),tile(np.log(k)),tile(rect)],-1)
    proxy=np.stack([np.log1p(r.max(-1)),np.log1p(r[:,:,0]),np.log1p(chi.max(-1)),tile(np.log(k)),c.min(-1)],-1)
    # Known schedules by method and LR. Fit a separate intercept and time slopes
    # for each of the six conditions; compare with the same model plus state.
    design=np.eye(6)[np.arange(len(KEYS))%6,None,:]
    sched=(design[:,:,:,None]*np.concatenate([np.ones_like(time[:,:,:1]),time],-1)[:,:,None,:]).reshape(12,len(T),-1)
    extra=proxy[:,:,[0,1,2,4]]
    return {'time':time,'proxy':proxy,'time+proxy':np.concatenate([time,proxy[:,:,[0,1,2,4]]],-1),
            'schedule':sched,'schedule+proxy':np.concatenate([sched,extra],-1),
            'schedule+no_cos':np.concatenate([sched,extra[:,:,:3]],-1),
            'proxy_no_cos':proxy[:,:,:4], 'time_alt':np.stack([time[:,:,0],time[:,:,1],tile(np.where(h,rect,1))],-1)}

def ridge(x,y,test,lam=1.):
    mu=x.mean(0)
    sd=x.std(0)
    sd[sd<1e-12]=1.
    x=(x-mu)/sd
    b=y.mean()
    w=np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]), x.T@(y-b))
    return b+((test-mu)/sd)@w

def score(y,p,raw):
    mse=np.mean((y-p)**2)
    out=dict(n=y.size,mse=mse,r2=1-mse/np.var(y),mae=np.mean(abs(y-p)))
    if raw is not None:
        high=raw>.5
        out.update(events=int(high.sum()),auc=auc(high,p),nu_pos_mse=np.mean((np.maximum(raw,0)-np.maximum(np.expm1(p),0))**2))
    return out

def cv(states,nu,loss):
    fs=features(states)
    table, matches = [], []
    def run(task,subset,mask,sel,names,lam=1.):
        if task=='nu':
            raw=nu[sel][:,mask].reshape(-1)
            y=np.log1p(np.maximum(raw,0))
        else:
            raw=None
            y=(np.roll(loss,-25,axis=1)-loss)[sel][:,mask].reshape(-1)
        for d,kind in enumerate(['seed','lr']):
            labels=np.repeat([KEYS[i][d] for i in sel],mask.sum())
            for name in names:
                if kind=='lr' and name.startswith('schedule'):
                    continue
                x=fs[name][sel][:,mask].reshape(len(y),-1)
                pred=np.empty_like(y)
                meta=dict(task=task,subset=subset,split=kind,model=name,ridge=lam)
                for f in np.unique(labels):
                    v=labels==f
                    pred[v]=ridge(x[~v],y[~v],x[v],lam)
                    table.append(dict(**meta,held=f,**score(y[v],pred[v],raw[v] if raw is not None else None)))
                assert np.isfinite(pred).all()
                table.append(dict(**meta,held='pooled',**score(y,pred,raw)))
                if task=='nu' and subset=='all' and lam==1. and kind=='seed':
                    # Keep each trajectory's held-out scores for a paired comparison.
                    for j,(s,l,m) in enumerate(KEYS):
                        a=y.reshape(12,-1)[j]
                        b=pred.reshape(12,-1)[j]
                        matches.append(dict(seed=s,lr=l,method=m,model=name,**score(a,b,raw.reshape(12,-1)[j])))
    ids=list(range(12))
    main=['time','proxy','time+proxy','proxy_no_cos','time_alt','schedule','schedule+proxy','schedule+no_cos']
    run('nu','all',PROBE,ids,main)
    for lam in (.01,100.):
        run('nu','all',PROBE,ids,main[:3],lam)
    for subset,mask in [('startup',T<=225),('tail',PROBE&(T>225)),('every5',T%5==0),('after5',PROBE&(T>5))]:
        run('nu',subset,mask,ids,main[:3])
    for m in METHODS+['AdamW_only']:
        ix=[i for i,(_,_,a) in enumerate(KEYS) if a==m or (m=='AdamW_only' and a!='RAdam')]
        run('nu',m,PROBE,ix,main[:3])
    run('delta_train25','all',T<=6725,ids,main[:3]+main[5:])
    write('cv', [dict(events='',auc='',nu_pos_mse='') | row for row in table])
    write('cv_by_run',matches)
    # Same optimizer, LR and t differenced across seeds. Hold out one LR, no step shuffling.
    dy=np.diff(np.log1p(np.maximum(nu[:,PROBE],0)).reshape(2,6,-1),axis=0)[0]
    dx=np.diff(fs['proxy'][:,PROBE].reshape(2,6,-1,5),axis=0)[0]
    paired=[]
    for rate in LR:
        v=np.array([l==rate for s,l,m in KEYS[:6]])
        x=dx[~v].reshape(-1,5)
        y=dy[~v].reshape(-1)
        p=ridge(np.vstack([x,-x]),np.r_[y,-y],dx[v].reshape(-1,5))
        z=dy[v].reshape(-1)
        paired.append(dict(held_lr=rate,n=len(z),mse_time=np.mean(z**2),mse_proxy=np.mean((z-p)**2),
                           skill_over_zero=1-np.mean((z-p)**2)/np.mean(z**2)))
    write('paired_seed_contrast',paired)
    # Identical proxy inputs on the first update imply a lower bound on paired MSE.
    diff=np.max(abs(fs['proxy'][::3,0]-fs['proxy'][1::3,0]),axis=1)
    same=diff==0
    print('first-step maximum proxy discrepancies',diff,'exact pairs',same.sum())
    iy=np.unravel_index(np.nanargmax(nu),nu.shape)
    print('largest nu:', KEYS[iy[0]], iy[1]+1, nu[iy])
    print('strongest raw outlier squared share',nu[iy]**2/np.nansum(np.maximum(nu,0)**2))
    print('start MSE floor log for exact pairs only',np.mean((np.log1p(nu[::3,0][same])-np.log1p(nu[1::3,0][same]))**2)/4)
    for row in table:
        if row['held']=='pooled' and row['ridge']==1:
            print(row['task'],row['subset'],row['split'],row['model'],*(round(row[k],6) for k in ['mse','r2','mae','auc','nu_pos_mse'] if k in row))
    print(paired)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    vals,states,nu,loss=load()
    summarize(vals,states,nu,loss)
    cv(states,nu,loss)

