"""Fresh-process timing, one CPU thread and rotating method order."""
from common import np,save,time
from scipy.linalg import cho_solve
from gramaudit_vector_fit import (CASES,TRAIN,TEST,LIB,ORDER,init,student,
    training,nuisance,outer,gram,solver,draws,equation,posterior,
    hermite,centered,chart,continuous,angles)
from gramaudit_vector import proxy

SEED=3187870000
IDS=(1,8,10,17)
METHODS=('raw','teacher','triangle','frame6','tensor9','tensor16','H3','dense')
DEPLOY=('prior','student','strong')


def fit(case,method,seed):
    K,m,la=case
    b=la/np.sqrt(K)
    tic=time.perf_counter
    start=tic()
    W=init(seed+70)
    d=draws(TRAIN,K,m,seed)
    t=np.random.default_rng(seed+1).uniform(-1.,1.,(TRAIN,2))
    y,g,f=training(d,t,m,la,W)
    target=t[:,None,:]*np.array([1.,-1.])[None,:,None]
    raw=outer(f,(g-target)/b)
    base=tic()
    if method=='raw':
        L=raw
        pre=post=base
    elif method=='teacher':
        pre=post=base
        z=equation(y.reshape(-1,K,2),m,la/K,**LIB)
        high=posterior(z)[:,4:6].reshape(TRAIN,2,2)
        L=outer(f,(g-high)/b)
    else:
        F,e=nuisance(d,t,m,la,W)
        pre=tic()
        if method in ('triangle','frame6'):
            x,w=chart(t,method,phase=angles(d))
        elif method not in ('H3','dense'):
            x,w=chart(t,method)
        post=tic()
        if method=='H3':
            q=hermite(e,t,b)[2]
        elif method=='dense':
            q=continuous(e,t,b,ORDER)
        else:
            q=centered(e,t,x,w,b)
        L=raw-outer(F,q-target/b)
    label=tic()
    M=gram(f)
    R,C,ridge=solver(M)
    V=-cho_solve(C,L.mean(0))
    stop=tic()
    assert np.isfinite(V).all() and abs(R@V+L.mean(0)).max()<1.e-9
    return W,V,dict(physical=base-start,proxy=pre-base,chart=post-pre,
                    label=label-post,increment=label-pre,solve=stop-label,total=stop-start)


def predict(y,W,V,case,plan):
    K,m,la=case
    b=la/np.sqrt(K)
    tic=time.perf_counter()
    if plan=='strong':
        q=posterior(equation(y,m,la/K,**LIB))[:,4:6]
    else:
        q,f=student(y,m,la,W)
        if plan=='student':q+=b*(f@V)
    seconds=time.perf_counter()-tic
    assert np.isfinite(q).all()
    return seconds/len(y)


def run():
    rows=[]
    deploy=[]
    start=time.perf_counter()
    for i in IDS:
        case=CASES[i]
        K,m,la=case
        for j in range(-1,8):
            seed=SEED+700*i+75*(j+1)
            assert seed+70<3187890000
            choices=np.roll(METHODS,j)
            for pos,name in enumerate(choices):
                W,V,cost=fit(case,str(name),seed)
                if name=='H3':student_weights=V
                if j>=0:
                    rows.append(dict(i=i,rep=j,K=K,m=m,la=la,n=TRAIN,seed=seed,position=pos,
                                     method=name,**cost))
            d=draws(TEST//2,K,m,seed+10)
            t=np.random.default_rng(seed+11).uniform(-1.,1.,(TEST//2,2))
            y=training(d,t,m,la,W)[0].reshape(TEST,K,2)
            for pos,name in enumerate(np.roll(DEPLOY,j)):
                value=predict(y,W,student_weights,case,str(name))
                if j>=0:
                    deploy.append(dict(i=i,rep=j,K=K,m=m,la=la,n=TEST,seed=seed,position=pos,
                                       method=name,seconds=value))
        save('gramaudit_vector_timing_raw',rows)
        save('gramaudit_vector_deploy_raw',deploy)
        print(i,round(time.perf_counter()-start,2),flush=True)
    for source,name,keys in ((rows,'timing',list(cost)),(deploy,'deploy',['seconds'])):
        out=[]
        for i in IDS:
            K,m,la=CASES[i]
            for method in sorted({r['method']for r in source}):
                z=[r for r in source if r['method']==method and r['i']==i]
                assert len(z)==8
                record=dict(i=i,K=K,m=m,la=la,n=z[0]['n'],method=method,repeats=8)
                for k in keys:
                    x=[r[k]for r in z]
                    record[k]=np.median(x)
                    record[k+'_q25']=np.quantile(x,.25)
                    record[k+'_q75']=np.quantile(x,.75)
                out.append(record)
        save('gramaudit_vector_'+name,out)


if __name__=='__main__':run()
