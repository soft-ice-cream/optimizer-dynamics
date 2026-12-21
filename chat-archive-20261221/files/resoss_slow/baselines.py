"""Ridge with and without phase-harmonic features, circular AR and neural candidates."""
from features import *
from audio_data import read,WEIGHTS,OUT
import json
def design(ds,k=2,gaps=GRID,encoded=None):
    x,f=input_arrays(ds,gaps)
    a,b=unit(x.astype(np.complex128)).transpose(2,0,1)
    r=unit(f.astype(np.complex128))
    h=np.asarray(gaps)[None,:]
    def hold(z):return np.broadcast_to(z[:,None],r.shape)
    def extrap(z):
        inc=(z[:,1:]*z[:,:-1].conj()).sum(1)
        return z[:,[-1]]*np.exp(1j*h*np.angle(inc)[:,None])
    q=b*a.conj()**k
    own=[hold(b[:,j]) for j in [-3,-2,-1]]+[hold(b.mean(1)),extrap(b[:,-4:]),extrap(b)]
    linked=[hold(q[:,-l:].mean(1))*r**k for l in [LENGTH,3,1]]
    if encoded is None:encoded=encode(x,f,gaps,k)
    band=complex_of(encoded['cand']).astype(np.complex128)
    cols=np.stack(own+linked,-1)
    feat={'own':cols[...,:6],'v3':cols,'wide':np.concatenate((cols[...,:2],band),axis=-1),
          'history':band[...,:HYP],'carrier':band[...,HYP:]}
    return feat,dict(hold=hold(b[:,-1]),transport=linked[0],local=linked[-1],
                     velocity=extrap(b),phase_ar=extrap(q)*r**k)
def train_ridge(X,y,w,reg):
    w=w/w.sum()
    beta=[]
    for i in range(X.shape[1]):
        p=X[:,i]
        adj=p.conj().T*w
        beta.append(np.linalg.solve((adj@p).real+reg*np.eye(p.shape[-1]),(adj@y[:,i]).real))
    return np.stack(beta)
def apply_ridge(x,b):
    z=(x*b[None]).sum(-1)
    return z
def fit():
    ds=read('fit2')
    vs=read('dev2')
    tx,_=design(ds);vx,_=design(vs)
    y=complex_of(target(ds)).astype(np.complex128)
    vy=complex_of(target(vs)).astype(np.complex128)
    w=weights(ds['ids'],ds['note']).astype(float)
    vw=weights(vs['ids'],vs['note']).astype(float)
    model={};res={}
    for name in tx:
        trials=[]
        for reg in (1e-5,.0001,.001,.01,.1,1.):
            b=train_ridge(tx[name],y,w,reg)
            pred=apply_ridge(vx[name],b)
            score=float(np.average((abs(pred-vy)**2).mean(1),weights=vw))
            trials.append((score,reg,b))
            if reg==.01:
                model[name]=b
                res[name]=dict(dev=score,reg=reg)
        score,reg,b=min(trials,key=lambda z:z[0])
        model[name+'_cv']=b
        res[name+'_cv']=dict(dev=score,reg=reg)
    np.savez_compressed(WEIGHTS/'ridge.npz',**model)
    (WEIGHTS/'ridge.json').write_text(json.dumps(res,indent=2))
    print(res)
def predict(ds,k=2,encoded=None):
    x,r=design(ds,k,GRID,encoded)
    with np.load(WEIGHTS/'ridge.npz') as ck:
        for key in ck.files:r[key]=apply_ridge(x[key.removesuffix('_cv')],ck[key])
    return r
if __name__=='__main__':fit()
