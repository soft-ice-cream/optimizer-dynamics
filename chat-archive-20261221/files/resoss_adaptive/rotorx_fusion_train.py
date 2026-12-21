"""Prediction sets, tangent fitting and equal-width gates for a failed sensor."""
from rotorx_condition_finite import *
import rotorx_drop_train as drop
from rotorx_multi_model import fold_rows,subset
from rotorx_model import fit,infer
from rotorx_pre import pack
READOUTS=('none','static','clock','band','reverse','independent','jitter','slope')
ARMS=('static','clock','band','reverse','independent','jitter','slope')
NAMES=(*drop.BASIC,'diagonal_static','plain_integral','ridge_integral','diagonal_integral')
def assemble(tag,m):
    d,z=original(tag,m)
    base=drop.build(z)
    def verify(k):
        v=load(k)
        assert np.array_equal(d['note'],v.pop('note'))and np.array_equal(GRIDS[tag],v.pop('grid'))
        return v
    spatial=verify(CACHE/f'spatial_{tag}_{m}.npz')
    fixed={**{name:z[name]for name in drop.BASIC},**spatial}
    info=[];tangents={}
    t=np.asarray(GRIDS[tag])[None,None,:,None]*DURATION.get(tag,.2)/.2
    for k in PRIORS:
        v=verify(path_condition(tag,m,k))
        key=k+'_integral'
        a,b,c=(v[x]for x in ('x','y','cross'))
        J=a+b+c
        f=v['static']
        fixed[key]=f
        e=1.-abs(f[...,0])**2
        for name,value in dict(clock=t*J,band=t*b,first=t*a,reverse=t*(a+b-c),
              independent=t*(a+b),jitter=J,slope=t*t*J,scale=f,confidence=e[...,None]*f).items():
            tangents[k+'_dot_'+name]=(f,value)
        aligned=pack(f*base['anchor'][...,None].conj()).reshape(*base['anchor'].shape,-1)
        info.extend([v['quality'],abs(f),aligned])
    finite_values=verify(path_finite(tag,m))
    for k in MODES:fixed['finite_'+k]=finite_values[k]
    key='finite_static'
    fixed[key]=fixed['ridge_integral']
    pred=np.stack([fixed[k]for k in NAMES],axis=-2)
    features=dict(context=np.concatenate([base['context'],*info],axis=-1).astype('f'),pred=pred.astype('F'))
    for key in ARMS:
        names=[k+'_'+('band'if key=='independent'else key)for k in PRIORS]+['finite_'+key]
        features[key]=np.stack([fixed[name]for name in names],axis=-2).astype('F')
    return d,features,fixed,tangents
def candidate(a,k):
    extra=a['static'if k=='none'else k]
    p=np.concatenate([a['pred'],extra,np.zeros_like(extra[:,:,:,:1])],axis=-2)
    mask=np.ones(p.shape[3],bool)
    if k=='none':mask[len(NAMES):-1]=False
    return p,mask
def context(a,k):
    p,mask=candidate(a,k)
    n,s,q=p.shape[:3]
    return a['context'].reshape(n*s,q,-1),pack(p[...,0].reshape(n*s,q,-1)).astype('f'),mask
def predict(a,model):
    y,w=infer(a,model,True,context)
    k=str(model['key']);p,mask=candidate(a,k)
    w=w.reshape(p.shape[:-1])
    result=np.einsum('nshk,nshkr->nshr',w,p)
    if abs(result[...,0]-y.reshape(result.shape[:-1])).max()>1.e-6:raise ArithmeticError('phase')
    return result
def tangent_fit(terms,y,a):
    out={}
    for key,(f,d)in terms.items():
        num=np.mean((d[a].conj()*(y[a]-f[a])).real,axis=(0,1,2))
        den=np.mean(abs(d[a])**2,axis=(0,1,2))
        coef=num/np.maximum(den,1.e-14)
        if not key.endswith(('scale','confidence')):coef=np.maximum(0.,coef)
        out[key]=coef
    return out
def weights_path(k,f,seed=0):return WEIGHT/f'fusion_{k}_{f}_{seed}.npz'
def replicates(f):return tuple(2314800000+100*f+j for j in range(3))
def train(worker=0,total=1):
    d,u,fixed,terms=assemble('rotor',2)
    actual=truth('rotor',2)
    y=np.stack([actual['unit'],actual['normalized']],axis=-1)
    rows=[];coefs=[];linear=[];simple=[]
    names=list(fixed)
    for f,a,b,c in fold_rows(d):
        if f%total!=worker:continue
        t0=time.perf_counter()
        for k,v in tangent_fit(terms,y,a).items():coefs.append(dict(fold=f,key=k,phase=v[0],value=v[1]))
        risks=np.array([np.mean(abs(fixed[k][a]-y[a])**2,axis=(0,1,2))for k in names])
        for key,pool in [('static',NAMES),('all',names),
             ('clock',('ridge_static','ridge_clock','ridge_integral','finite_clock')),
             ('jitter',('ridge_static','ridge_jitter','ridge_integral','finite_jitter'))]:
            idx=[names.index(j)for j in pool]
            h=np.argmin(risks[idx],axis=0)
            simple.append(dict(fold=f,key=key,phase=pool[h[0]],value=pool[h[1]]))
        for k in READOUTS:
            p,m=candidate(u,k)
            width=int(np.sum(m)-1)
            model=drop.ridge_fit(p,y,a,b,width)
            archive(weights_path('linear_'+k,f),model,True)
            linear.append(dict(fold=f,key=k,phase=model['error'][0],value=model['error'][1],
                        phase_penalty=model['penalty'][0],value_penalty=model['penalty'][1]))
        tr=subset(u,a);dv=subset(u,b)
        ya=y[a,...,0].reshape(-1,4);yb=y[b,...,0].reshape(-1,4)
        for seed in replicates(f):
            for k in READOUTS:
                dest=weights_path(k,f,seed)
                if dest.exists():v=load(dest)
                else:
                    start=time.perf_counter()
                    v=fit(tr,ya,np.ones(len(ya)),dv,yb,np.ones(len(yb)),k,seed,steps=20,context_fn=context)
                    v.update(fold=f,seconds=time.perf_counter()-start)
                    archive(dest,v,True)
                rows.append(dict(fold=f,key=k,seed=seed,epoch=int(v['epoch']),valid=float(v['valid']),
                             seconds=float(v['seconds']),reload=float(v['err'])))
        print(f,'seconds',round(time.perf_counter()-t0,1),flush=True)
        for label,v in [('train',rows),('coefs',coefs),('linear',linear),('simple',simple)]:
            write(f'fusion_{label}_{worker}_{total}',v)
if __name__=='__main__':train(*map(int,sys.argv[1:]))
