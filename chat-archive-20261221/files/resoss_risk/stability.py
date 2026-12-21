from calibrate import draw,cap,POS,OUT,H,TOL,np,write,model
from protected import batch,OPTIONS

def runset(seed,n):
    obs=draw(seed,n)
    model.cache_clear()
    vals=np.empty((n,len(OPTIONS),H))
    b=np.empty((n,H))
    for pos in POS:
        ids=np.flatnonzero(obs['pos']==pos)
        for j in range(0,len(ids),96):
            k=ids[j:j+96]
            vals[k],b[k]=batch(obs['a'][k],obs['pre'][k],pos)
    d=vals-b[:,None]
    cuts=np.stack(cap(d,b,obs['y'],obs['mu']))
    if n==1200:return np.sort(cuts,axis=1)[:,47]
    return dict(base=((obs['y']-b)**2).mean(1),d=d,error=obs['y']-b,
                offset=obs['mu']-b,mirror=obs['mirror'],pos=obs['pos'])

def evaluate(x,scales):
    e=x['error'][:,None]
    m=x['offset'][:,None]
    d=x['d']
    base=x['base']
    rows=[]
    # Evaluate violations at the same numerical tolerances as the direct scores.
    A=np.cumsum(d*d,axis=2)
    B=np.cumsum(d*m,axis=2)
    cond=np.min(np.divide(B+np.sqrt(B*B+1e-8*A),A,out=np.ones_like(A),where=A>0),axis=2)
    a=A[:,:,-1]/H
    b=np.mean(d*e,axis=2)
    actual=np.divide(b+np.sqrt(b*b+(TOL+1.e-10)*a),a,out=np.ones_like(a),where=a>0)
    for j,name in enumerate(OPTIONS):
        for policy,arr in [('full',[1.]),('actual',scales[:,0,j]),('both',scales[:,1,j])]:
            for r,g in enumerate(arr):
                extra=g*g*a[:,j]-2*g*b[:,j]
                harm=extra>TOL+1.e-10
                assert np.array_equal(harm,g>actual[:,j])
                fail=g>cond[:,j]
                if r==0:
                    dx=g*d[:,j]
                    assert np.array_equal(fail,(dx*(dx-2*m[:,0])).cumsum(1).max(1)>1.e-8)
                rows.append(dict(method=name,policy=policy,rep=r,scale=g,
                    mse=base.mean()+extra.mean(),gain=-100*extra.mean()/base.mean(),
                    real_harm=harm.mean(),conditional_fail=fail.mean(),either=(harm|fail).mean()))
    write('stability',rows)
    tab=[]
    for name in OPTIONS:
        for policy in ['full','actual','both']:
            s=[v for v in rows if v['method']==name and v['policy']==policy]
            row=dict(method=name,policy=policy)
            for k in ['scale','gain','mse','real_harm','conditional_fail','either']:
                v=np.array([u[k] for u in s])
                row.update({k:v.mean(),k+'_min':v.min(),k+'_max':v.max()})
            tab.append(row)
            print(name,policy,*[round(float(row[k]),4) for k in ('scale','gain','gain_min','gain_max','real_harm','either')])
    write('stability_avg',tab)

if __name__=='__main__':
    x=runset(701883,6000)
    print('base',x['base'].mean(),flush=True)
    scales=[]
    for seed in range(420050,420080):
        scales.append(runset(seed,1200))
        if len(scales)%5==0:print('calibrations',len(scales),flush=True)
    scales=np.stack(scales)
    np.savez_compressed(OUT/'stability.npz',scales=scales,**x)
    evaluate(x,scales)
