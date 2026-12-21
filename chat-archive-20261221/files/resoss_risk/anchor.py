"""Independent test of changing the reference for the one-step constraint."""
from calibrate import draw,cap,POS,N,H,OUT,np,write,TOL
from protected import geometry,G,track,actions,intervals,ALPHA,run_nn
from diagnose import history_only
NAMES=['point_fixed','point_history','point_gru_history','point_enhanced_history','mid_history']

def infer(a,pre,pos):
    old,new=geometry(pos)
    b1=history_only(dict(a=a,pre=pre,pos=np.full(len(a),pos)))
    m,l=track(a,pre,pos,pos,*old)
    alt,v=track(a,pre,pos,-pos,*new)
    def combine(x,y):
        u=np.concatenate((x[:,:G],y,x[:,G:]),axis=1)
        return np.ascontiguousarray(u.transpose(0,2,1))
    means,logs=combine(m,alt),combine(l,v)
    z,diag=actions(means,logs,ALPHA)
    b0=z[:,0]
    low,high=intervals(means,logs,b1,diag[:,1],ALPHA).transpose(1,0,2)
    def clip(y):return b1+np.clip(y-b1,low,high)
    nn=[clip(run_nn(a,pre,pos,m,l,net)) for net in ('raw','evidence')]
    p=np.stack([z[:,5],clip(z[:,4]),*nn,b1+(low+high)*.5],1)
    return b0,b1,p

def reconstruct(a,history,pos,method='point_history',scale=1.):
    """Causal predictions. Use scale from anchor.csv for the tested fixed calibration."""
    a=np.asarray(a,dtype=float)
    pre=np.ascontiguousarray(history,dtype=float)
    if a.ndim!=2 or len(a)==0 or pre.shape!=(len(a),N) or not N<a.shape[1]<=N+H:
        raise ValueError('expected [B,96+t] and [B,96], 1<=t<=96')
    if not 0<=pos<=1 or not 0<=scale<=1 or method not in NAMES:
        raise ValueError('invalid position, method or scale')
    if not np.isfinite(a).all() or not np.isfinite(pre).all():
        raise ValueError('missing input')
    t=a.shape[1]-N
    a=np.ascontiguousarray(np.pad(a,((0,0),(0,H-t))))
    j=NAMES.index(method)
    pieces=[]
    for i in range(0,len(a),96):
        b0,b1,p=infer(a[i:i+96],pre[i:i+96],float(pos))
        b=b1 if j else b0
        pieces.append(b[:,:t]+scale*(p[:,j,:t]-b[:,:t]))
    return np.concatenate(pieces)

def predict(obs):
    b0,b1=[np.empty((len(obs['a']),H)) for _ in range(2)]
    p=np.empty((len(b0),len(NAMES),H))
    for pos in POS:
        ids=np.flatnonzero(obs['pos']==pos)
        for j in range(0,len(ids),96):
            ix=ids[j:j+96]
            b0[ix],b1[ix],p[ix]=infer(obs['a'][ix],obs['pre'][ix],pos)
    return b0,b1,p

def sim(seed,n):
    obs=draw(seed,n)
    b0,b1,p=predict({k:obs[k] for k in ('a','pre','pos')})
    return obs,b0,b1,p

def run():
    c,b0,b1,p=sim(90834112,1200)
    caps=np.concatenate([cap(p[:,:1]-b0[:,None],b0,c['y'],c['mu'])[1],
                  cap(p[:,1:]-b1[:,None],b1,c['y'],c['mu'])[1]],1)
    scales=np.sort(caps,axis=0)[47]
    t,b0,b1,p=sim(90834113,6000)
    rows=[]
    mse0=((b0-t['y'])**2).mean(1)
    mse1=((b1-t['y'])**2).mean(1)
    losses=[mse0,mse1]
    y=t['y']
    groups=[('all',np.ones(len(y),bool))]
    groups.extend((str(pos),t['pos']==pos) for pos in POS)
    groups.extend((s,t['mirror']==v) for v,s in enumerate(('same','mirror')))
    saved=dict(caps=caps,pos=t['pos'],mirror=t['mirror'])
    for j,method in enumerate(NAMES):
        b=b0 if j==0 else b1
        step=scales[j]*(p[:,j]-b)
        z=b+step
        mse=((z-y)**2).mean(1)
        losses.append(mse)
        metrics=[]
        for k,ref in enumerate([b0,b1]):
            u=z-ref
            fail=(u*(u-2*(t['mu']-ref))).cumsum(1).max(1)>1.e-8
            harm=mse-[mse0,mse1][k]>TOL+1e-10
            metrics.extend([harm,fail,harm|fail])
        saved[method]=np.column_stack([mse,*metrics])
        for label,ix in groups:
            avg=mse[ix].mean()
            row=dict(method=method,scale=scales[j],group=label,n=ix.sum(),mse=avg,
                fixed=mse0[ix].mean(),history=mse1[ix].mean(),gain_fixed=100*(1-avg/mse0[ix].mean()),
                gain_history=100*(1-avg/mse1[ix].mean()),update_rate=(np.abs(step[ix])>1e-10).mean())
            for k,key in enumerate(['harm_fixed','fail_fixed','either_fixed','harm_history','fail_history','either_history']):
                row[key]=metrics[k][ix].mean()
            rows.append(row)
            if label=='all' or j==1:print(method,label,*[round(float(row[key]),5) for key in ('scale','mse','gain_fixed','gain_history','either_fixed','either_history')])
    write('anchor',rows)
    saved.update(fixed=mse0,history=mse1)
    np.savez_compressed(OUT/'anchor.npz',**saved)
    scores=np.stack(losses,1)
    labels=['fixed','history',*NAMES]
    rng=np.random.default_rng(831607)
    draws=np.vstack([scores[rng.integers(0,len(y),(100,len(y)))].mean(1) for _ in range(40)])
    pairs=[]
    for j in [1,2,4,5,6,0]:
        lo,hi=np.percentile(100*(1-draws[:,3]/draws[:,j]),[2.5,97.5])
        pairs.append(dict(method=labels[3],ref=labels[j],gain=100*(1-scores[:,3].mean()/scores[:,j].mean()),low=lo,high=hi))
    write('anchor_pairs',pairs)

if __name__=='__main__':run()
