"""Training on the observed (phase marginalized) endpoint density.

The auxiliary thermal and phase innovations are used only in zero-mean
terms. The target is a fixed numerical likelihood. Quadrature ablations
compare a training stencil with a denser, unpruned mixture at evaluation.
"""
from phaseop_dev import *
def tangent(a,d):
    z=a['last']+unstack(a['bias'])
    t=mv(a['W'],stack(1j*d.freq*z))
    return t/np.maximum(1.e-12,np.sqrt(inner(t,t)))[:,None]
def projection(t,avg=1.):
    return np.eye(4)-avg*outer(t,t)
def project(v,P):
    x,V=invert(v)
    return vector(mv(P,x),P@V@P.transpose(0,2,1))
def points(a,y,d,size=1024,radius=7.5,keep=128,guard=0.):
    R,U,p=grid(d,size,radius)
    rot=unstack(R)
    Z=stack(unstack(y)[:,None]*rot[None])
    base=stack(a['last'])+a['bias']
    # Observation coordinates at all trial angles, without using its true angle.
    Y=Z-base[:,None]-(a['D'].reshape(-1,U.shape[-1])@U.T).reshape(len(Z),4,len(p)).transpose(0,2,1)
    v=Y@a['W'].transpose(0,2,1)
    xx=inner(v,v)
    logw=p-.5*xx
    z=logsumexp(logw,axis=1)
    logref=z-np.linalg.slogdet(a['L'])[1]-2.*np.log(2.*np.pi)
    if guard:
        t=np.log(6.)-2.*np.log(4.*np.pi)-4.*np.log1p(.25*inner(y,y))
        logq=np.log(guard/(1.-guard))+t-logref
    else:logq=np.full(len(z),-1.e6)
    r=np.exp(logw-z[:,None])
    s=(r[:,None]@v)[:,0]
    A=(v.transpose(0,2,1)*r[:,None])@v
    if len(p)>keep:
        criterion=p-.20*xx
        ids=np.argpartition(-criterion,kth=keep-1,axis=1)[:,:keep]
        ix=np.arange(len(z))[:,None]
        v=v[ix,ids]
        logw=logw[ix,ids]
    w=logw-z[:,None]
    keepmass=logsumexp(w,axis=1)
    prob=1./(1.+np.exp(np.clip(logq,-500.,500.)))
    score=vector(s,A-np.eye(4))*prob[:,None]
    return dict(revision=np.full(len(z),2),points=v,logw=w,logq=logq,logref=logref,discard=-np.expm1(keepmass),score=score,
                tng=tangent(a,d))
def query(z,t,y,d,keep=128,size=None,radius=7.5,guard=0.,batch=256):
    out=[]
    if size is None:
        size=max(640,64*int(np.ceil(d.m*d.nu/d.heat)))
    for j in range(0,len(t),batch):
        k=slice(j,j+batch)
        _,a=input_data(z[k],t[k],d)
        out.append(points(a,y[k],d,size,radius,keep,guard))
    return {k:np.concatenate([a[k]for a in out]) for k in out[0]}
def replay(a,d,s,batch=1024):
    out=[]
    for j in range(0,len(a['z']),batch):
        k=slice(j,j+batch)
        e,c=draws(len(a['z'][k]),d,s+100*(j//batch)+1)
        q=physical(a['z'][k],a['t'][k],e,c,d)
        out.append(stack(q['end']))
        assert abs(q['peak']-a['peak'][k]).max()<1.e-11
    return np.concatenate(out)
def projection_terms(a,p,d):
    t=p['tng']
    P=projection(t) if d.nu>0. else np.broadcast_to(np.eye(4),(len(t),4,4))
    q=p['score']
    # P projects the complete-data control; in 'normal' it also restricts
    # the output, a biased change to the learned model, not a new label.
    v=dict(score=q,normal=project(q,P))
    for key in ('full','micro','microphase','mixed','thermal'):
        delta=a['raw']-a[key]
        v['along_'+key]=q-delta
        v['project_'+key]=q-project(delta,P)
        v['normal_'+key]=project(q-delta,P)
        v['joint_'+key]=a[key]
    v['shared']=project(a['raw'],P)
    return v
def cache(m,i):return ROOT/'quotient_cache'/f'dev_{m}_{i}.npz'
def light(a):
    return {k:v.astype(np.float32)if k in ('points','logw')else v for k,v in a.items()}
def run(worker,total):
    tic=time.perf_counter();rows=[]
    cases=[(m,i)for i in (2,6,11,0,1,15,7,10,12,13,14,3,4,5,8,9)for m in (2,3,1)if file(m,i).exists()]
    for j,(m,i)in enumerate(cases):
        if j%total!=worker:continue
        d=design(m,i)
        a=load(file(m,i))['train']
        p=load(cache(m,i)) if cache(m,i).exists() else {}
        if 'revision'not in p:
            y=replay(a,d,init(m,i))
            p=query(a['z'],a['t'],y,d)
            p.update(end=y)
            dump(cache(m,i),light(p))
        v=projection_terms(a,p,d)
        err=p['discard']
        q=[dict(m=m,i=i,method=k,total=inner(x,x).mean(),first=inner(x[:,:4],x[:,:4]).mean(),
                 second=inner(x[:,4:],x[:,4:]).mean(),max_discard=err.max(),avg_discard=err.mean(),
                 p95=np.quantile(inner(x,x),.95),peak=inner(x,x).max())for k,x in v.items()]
        rows.extend(q)
        save(f'quotient_label_{worker}',rows)
        print(m,i,round(time.perf_counter()-tic,2),'lost %.3g'%err.max(),
              *['%.3g'%inner(v[k],v[k]).mean() for k in ('score','project_full','project_micro','project_microphase','along_microphase')],flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
