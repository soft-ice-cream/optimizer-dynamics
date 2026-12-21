"""Cross-fitted resonant labels and strong same-observation controls."""
from rotorx_weak import *
import rotorx_graph_learn as model
import rotorx_graph_study as baseline

@lru_cache(None)
def dictionary(m,h=H,mode='frame',memory=-1):
    # Reuse measured lag products. Each lag pair touches a disjoint row
    # of the sparse linear operator, so dense multiplication is per r.
    panels=kernels(m,h,mode,memory)
    packages={}
    for r in sorted(set(k[0]for k in panels)):
        labels=[k for k in panels if k[0]==r]
        if mode=='point':
            labels=[k for k in labels if k[-1]in ('balanced','noise')]
        weights=np.stack([panels[k].toarray()for k in labels],axis=-1)
        i,j=np.where(np.max(abs(weights),axis=-1)>0.)
        diag=np.eye(h).reshape(h*h)
        X=(weights*diag[:,None,None]).sum(axis=0)
        Y=(weights*diag[None,:,None]).sum(axis=1)
        # Only the uncentered solution needs reference power slopes.
        keys=np.flatnonzero([k[-1]=='noise'for k in labels])
        more=[(*labels[v][:3],s)for s in ('xc','yc')for v in keys]
        packages[r]=labels+more,i,j,weights[i,j,:],-X[:,keys],-Y[:,keys]
    return packages
def measure_fast(x,y,m,mode='frame',memory=-1):
    X=features(x,0.);Y=features(y,0.)
    a={}
    for r,(tags,i,j,W,Q,P)in dictionary(m,x.shape[1],mode,memory).items():
        cross=(X[:,i]*Y[:,j].conj()).real@W
        u=np.column_stack([cross,Y.real@Q,X.real@P])
        a.update(zip(tags,u.T))
    return a
def check():
    out=[]
    rng=np.random.default_rng(2316980000)
    for m in (2,3,4):
        _,x,y=model.sample(19,m,rng,.03,.3,'colored',1,'action')
        for mode in ('frame','point'):
            a=measure(x,y,m,mode)
            b=measure_fast(x,y,m,mode)
            err=max(abs(a[k]-v).max()for k,v in b.items())
            ref=moments(x,y,m,'arbitrary'if mode=='frame'else'point')
            err=max(err,abs(ref-b[2,1,0,'noise']).max())
            if err>1.e-7:raise ArithmeticError(('readout',err,m,mode))
            out.append(dict(m=m,mode=mode,labels=len(b),error=err))
    write('weak_dictionary_check',out)
def design(keys):
    # Columns for the mean response, and the first corrections in L and c.
    return np.array([(0.,0.,0.)if k in ('xc','yc')else(1.,2.-r,.5*(a+b-1.))
                     for r,a,b,k in keys])
def coefficients(Q,D,order='first',penalty=.006):
    p=D[:,0]
    scale=np.diag(Q)
    M=Q+penalty*np.diag(np.maximum(scale,1.e-14))
    if order=='first':A=D[:,:1]
    elif order=='second':A=D
    elif order=='drift':A=D[:,:2]
    else:raise KeyError(order)
    V=np.linalg.solve(M,A)
    v=V@np.linalg.pinv(A.T@V,rcond=1.e-10)[:,0]
    if abs(p@v-1.)>1.e-7 or max(abs(A.T@v-np.eye(A.shape[1])[:,0]))>1.e-7:
        raise ArithmeticError(('coefficients',A.T@v))
    return v
def crossfit(d,mode='frame'):
    keys=list(d);Q=np.column_stack(list(d.values()))
    n=len(Q);fold=np.arange(n)%2==0
    D=design(keys)
    r,a,b,_=zip(*keys)
    exact=np.array([(l,i,j)==(2,1,0)for l,i,j,_ in keys])
    fixed=np.array([l==2 for l in r])
    only_signal=np.array([k[-1]=='balanced'for k in keys])
    preferred=np.array([k[-1]in ('balanced','noise','xc','yc')for k in keys])
    allcols=np.ones(len(keys),bool)
    sets=dict(exact=(exact,'first'),first=(allcols,'first'),
              second=(allcols,'second'),drift=(allcols,'drift'),fixed=(fixed,'first'),
              balanced=(only_signal,'first'),compact=(preferred,'first'))
    if mode=='point':sets={k:sets[k]for k in ('first','exact','drift','second')}
    output={}
    for label,(select,order)in sets.items():
        pred=np.zeros(n)
        for test in (fold,~fold):
            R=Q[~test][:,select]
            w=coefficients(R.T@R/len(R),D[select],order)
            pred[test]=Q[test][:,select]@w
        output[mode+'_'+label]=pred
    for l,i,j,k in keys:
        if k=='balanced':
            output[f'{mode}_{l}{i}{j}']=d[l,i,j,k]
    return output
def observe(n,m,q,noise,law,kind,sign,seed,include_point=True):
    rng=np.random.default_rng(seed)
    cov=[];panels={'frame':[]}
    if include_point:panels['point']=[]
    for sl in parts(n,256):
        u,x,y=model.sample(sl.stop-sl.start,m,rng,q,noise,law,sign,kind)
        cov.append(dict(u=u,**model.rivals(x,y,m),**baseline.additional(x,y,m)))
        for mode in panels:panels[mode].append(measure_fast(x,y,m,mode))
    z=mixed(cov);u=z.pop('u')
    C=z.pop('response')
    for old in ('ordinary_fit','physical_fit'):z[old]=model.old.crossfit(C,m,H,old)
    full=z.pop('full')
    z['aggregate_loose']=model.old.crossfit(full,m,H,'flat_fit')
    for mode,parts0 in panels.items():
        values=mixed(parts0)
        z.update(crossfit(values,mode))
        z[mode+'_noise']=values[2,1,0,'noise']
    return u,z
def trial(n,m,q,noise,law,kind,sign,seed):
    u,z=observe(n,m,q,noise,law,kind,sign,seed)
    estimate=model.fit(u,z,kind,(),seed)
    truth=model.truth(model.NODES,q,m,sign,law,kind)
    return {k:model.MASS@((v-truth)**2)for k,v in estimate.items()}
PILOT=(*baseline.CASES,('colored',.04,.4,'action'),('white',.04,.8,'action'),
       ('jitter',.04,.3,'mixed'),('colored',.005,.1,'action'),('colored',.1,.1,'action'))
def pilot():
    check()
    out=[]
    for m in (2,3,4):
        for j,(law,q,noise,kind)in enumerate(PILOT):
            begin=time.perf_counter()
            a=[]
            for i in range(8):
                seed=2316981000+1000*m+20*j+i
                a.append(trial(2048,m,q,noise,law,kind,2*(i%2)-1,seed))
            v={k:np.mean([r[k]for r in a])for k in a[0]}
            for key,risk in v.items():
                out.append(dict(m=m,case=j,law=law,q=q,noise=noise,kind=kind,key=key,risk=risk))
            print(m,j,round(time.perf_counter()-begin,1),sorted(v,key=v.get)[:3],
                  *[round(v[t]/v['aggregate_loose'],2)for t in ('frame_exact','frame_first','frame_fixed','frame_drift','frame_second','point_first')],flush=True)
    write('weak_pilot',out)
if __name__=='__main__':pilot()
