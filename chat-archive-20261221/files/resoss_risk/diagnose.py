"""Post-hoc diagnostics. Same 6000 records, no changes to predictors or calibration."""
from calibrate import draw,POS,OUT,H,N,np,write,model
from protected import OPTIONS,geometry,track,G
from scipy.special import softmax

def history_only(d):
    # Infer dynamics from the common prefix. Propagate each mean without using gap measurements.
    pred=np.empty((len(d['pos']),H))
    for pos in POS:
        ids=np.flatnonzero(d['pos']==pos)
        F,K,V,L=geometry(pos)[0]
        k=K[:G].copy()
        k[:,2*N:]=0.
        for j in range(0,len(ids),96):
            ix=ids[j:j+96]
            a=d['a'][ix].copy()
            a[:,N:]=0.
            u,ll=track(a,d['pre'][ix],pos,pos,F[:G],k,V[:G],L[:G])
            pred[ix]=np.einsum('bi,bit->bt',softmax(ll[:,:,0],axis=1),u)
    return pred

def main():
    with np.load(OUT/'stability.npz') as f:
        x=dict(f)
    obs=draw(701883,6000)
    np.testing.assert_array_equal(x['pos'],obs['pos'])
    np.testing.assert_array_equal(x['mirror'],obs['mirror'])
    b=obs['y']-x['error']
    alt=history_only({k:obs[k] for k in ['pos','a','pre']})
    alt_loss=((alt-obs['y'])**2).mean(1)
    np.savez_compressed(OUT/'prefix_reference.npz',loss=alt_loss)
    labels=['open','prefix_bank',*OPTIONS]
    delta=np.concatenate([np.zeros_like(b[:,None]),(alt-b)[:,None],x['d']],1)
    rows=[]
    groups=[('all','all',np.ones(len(b),bool))]
    groups.extend(('post',label,obs['mirror']==j) for j,label in enumerate(['same','mirror']))
    groups.extend(('pos',p,x['pos']==p) for p in POS)
    pairs=[]
    for policy in ['full','both']:
        scales=np.ones((1,len(labels))) if policy=='full' else np.column_stack([np.ones((30,2)),x['scales'][:,1,:]])
        a=np.mean(delta*delta,2)
        v=np.mean(delta*x['error'][:,None],2)
        mse=x['base'][:,None]+a*np.mean(scales**2,0)-2*v*np.mean(scales,0)
        for key,val,ix in groups:
            score=mse[ix].mean(0)
            for i,label in enumerate(labels):
                change=(np.abs(delta[ix,i])>1.e-10).mean()*(scales[:,i]>0).mean()
                rows.append(dict(policy=policy,group=key,value=val,n=ix.sum(),method=label,
                    update_rate=change,mse=score[i],gain_open=100*(1-score[i]/score[0]),
                    gain_prefix=100*(1-score[i]/score[1])))
        rng=np.random.default_rng(73402)
        comps=[('point_gru','gru'),('point_enhanced','enhanced'),('point288','prefix_bank'),
               ('point288','point_enhanced'),('point288','ledger288'),('point_gru','open'),
               ('point_enhanced','open')]
        draws=[]
        for _ in range(40):
            idx=rng.integers(0,len(mse),(100,len(mse)))
            draws.append(mse[idx].mean(axis=1))
        samples=np.concatenate(draws)
        for left,right in comps:
            j,k=labels.index(left),labels.index(right)
            lo,hi=np.percentile(100*(1-samples[:,j]/samples[:,k]),[2.5,97.5])
            pairs.append(dict(policy=policy,method=left,ref=right,
                gain=100*(1-mse[:,j].mean()/mse[:,k].mean()),low=lo,high=hi))
    write('diagnostics',rows)
    write('diagnostic_pairs',pairs)
    for row in rows:
        if row['policy']=='both' and row['method'] in ('prefix_bank','point288','point_enhanced'):
            print(row['value'],row['method'],*[round(float(row[k]),4) for k in ('mse','update_rate','gain_open','gain_prefix')])
if __name__=='__main__':main()
