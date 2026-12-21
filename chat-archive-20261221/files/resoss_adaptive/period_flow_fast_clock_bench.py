"""Joint thermal and periodic clock control study on independent dev samples.

The target is the score for z under theta=.8 erf(z/sqrt(2)). Control columns
are conditionally centered. Pilot fitting and cross-fitting never use the
same records for fitting a coefficient and applying it to those records.
"""
from common import np,save,record,time
from posterior_gate import coupling
from period_core import draws,TAU,S
from period_shift import mask,smooth,velocity
from period_flow_fast_bounded import parts
from period_flow_fast_clock import invariant

def signals(d,m,t,r):
    y,raw,heat,C,peak=parts(d,m,t)
    n,K=y.shape[:2]
    shared=mask(d)
    eps=TAU/K;scale=np.sqrt(eps/S)
    tic=time.perf_counter()
    z=smooth(d,y)
    smooth_v=scale*velocity(z,d,m,shared)
    sm_ms=(time.perf_counter()-tic)*1.e3/n
    tic=time.perf_counter()
    inv=invariant(d,m,t,y)
    inv_ms=(time.perf_counter()-tic)*1.e3/n
    bare=invariant(d,m,t,y,attenuation=False)
    raw_v=scale*velocity(y,d,m,shared)
    def apply(v):return np.einsum('nkl,nkl->n',C,v)
    orig=apply(smooth_v)
    correction=apply(inv)
    score=dict(path=raw,force=heat,smooth=heat+orig,invariant=heat+correction,
               bare=heat+apply(bare),unfiltered=heat+apply(raw_v))
    # Two independent velocity columns or a single column on common clocks.
    groups=np.empty((n,K,3))
    groups[:,:,:2]=C*(~shared)[:,None,None]
    groups[:,:,2]=C.sum(2)*shared[:,None]
    x,b=z.transpose(2,0,1)
    power=(x.conj()**m)*b
    A=abs(x)**2;B=abs(b)**2
    def mix(features):
        result=np.einsum('nkl,nkf->nlf',groups,np.stack(features,axis=2))
        return result.reshape(n,-1)
    # Generic local moments and a strong phase-aware amplitude dictionary.
    generic=mix([np.ones_like(A),x.real,x.imag,b.real,b.imag,A,B,
                 (x.conj()*b).real,(x.conj()*b).imag])
    harmonic=mix([u*f for u in (power.real,power.imag)
               for f in (1.,1./(.03+A),1./(.03+B),1./(.03+A+B),
                         1./(.2+A),1./(.2+B))])
    # Changes to analytic velocities, including a second quadrature.
    perp=z.copy();perp[:,:,1]*=-1j
    alternate=apply(scale*velocity(perp,d,m,shared))
    scalar=np.column_stack([heat-raw,orig])
    base=np.column_stack([heat-raw,orig,alternate,correction-orig,apply(raw_v)-orig,
                          (C[:,:,1]*smooth_v[:,:,1]).sum(1)*(~shared)])
    static=np.column_stack([np.ones(n),shared,t,t*t,d[5][:,0],d[6].mean(1)])
    schedule=np.einsum('na,nb->nab',base,static).reshape(n,-1)
    designs=dict(scalar=scalar,schedule=schedule,generic=generic,harmonic=harmonic)
    values={'label_'+k:r*v for k,v in score.items()}
    values.update({'X_'+k:r[:,None]*v for k,v in designs.items()})
    values.update(shared=shared,peak=peak)
    return values,(sm_ms,inv_ms)

def dataset(m,origin,size):
    data=[];tm=[]
    for k in range(size//256):
        d=draws(256,12,m,origin+k)
        t,r=coupling(np.random.default_rng(origin+1000+k).normal(size=256))
        q,cost=signals(d,m,t,r)
        data.append(q);tm.append(cost)
    return {k:np.concatenate([d[k]for d in data])for k in data[0]},np.median(np.asarray(tm),axis=0)

def fit(X,z,lam):
    # No intercept or feature centering: every term must be a pure control.
    gram=X.T@X
    scale=np.diag(gram).copy()
    return np.linalg.solve(gram+np.diag(lam*np.maximum(scale,1.e-12)),-X.T@z)

def calibrated(train,test):
    # Fixed penalty in standardized units, no hyperparameter search.
    estimates={}
    for key,ref,lam in (('scalar','smooth',.02),('schedule','smooth',.10),
                         ('generic','force',.05),('harmonic','force',.05)):
        A=train['X_'+key];b=train['label_'+ref];X=test['X_'+key];t=test['label_'+ref]
        for n in (2048,len(b)):
            estimates[key+'_'+str(n)]=t+X@fit(A[:n],b[:n],lam)
        if key in ('scalar','schedule'):
            val=np.zeros_like(t)
            for start in range(0,len(t),2048):
                for off in (0,1024):
                    i=start+off;j=start+1024-off
                    w=fit(X[j:j+1024],t[j:j+1024],lam)
                    val[i:i+1024]=t[i:i+1024]+X[i:i+1024]@w
            estimates[key+'_crossfit']=val
    return estimates

def run():
    rows=[];timings=[]
    for m in (1,2,3):
        base=1457500000+m*100000
        pilot,ms0=dataset(m,base,32768)
        test,ms=dataset(m,base+10000,32768)
        y={k[6:]:v for k,v in test.items() if k.startswith('label_')}
        y.update(calibrated(pilot,test))
        timings.append(dict(m=m,seed_pilot=base,seed_dev=base+10000,n=len(y['smooth']),
                   smooth_ms=ms[0],invariant_ms=ms[1],saturated=int((test['peak']>4.).sum())))
        for group in ('total','shared','independent'):
            keep=(np.ones(len(y['smooth']),bool) if group=='total' else (test['shared']==(group=='shared')))
            b=y['smooth'][keep]
            nb=b@b
            for key,val in y.items():
                x=val[keep];d=x-b
                ratio=x@x/nb
                err=np.zeros(len(keep));err[keep]=x*x-ratio*b*b
                approx=err.reshape(-1,2048).sum(1)
                se=approx.std(ddof=1)*np.sqrt(len(approx))/nb
                block=np.zeros(len(keep));block[keep]=d
                diffs=block.reshape(-1,2048).sum(1)
                rows.append(dict(m=m,group=group,n=len(x),method=key,score2=x@x/len(x),
                         ratio=ratio,block_se=se,diff_mean=d.mean(),
                         diff_se=diffs.std(ddof=1)*np.sqrt(len(diffs))/len(x),
                         largest_share=(x*x).max()/(x@x)))
            print(m,group,[(r['method'],round(r['ratio'],4),round(r['block_se'],4))
                for r in rows if r['m']==m and r['group']==group],flush=True)
        save('period_global_flow_clock_dev',rows)
        save('period_global_flow_clock_cost',timings)
if __name__=='__main__':run()
