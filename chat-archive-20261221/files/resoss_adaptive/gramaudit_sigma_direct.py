"""Sensitivity check: held-out data use only physical observations and labels.

Training-side Rao–Blackwellization is retained. These are the same seeds as
the main comparison, not independent evidence. The validation function does
not generate a proxy or read any hidden training variable.
"""
from common import np,save,table,time,sys
from scipy.linalg import cho_factor,cho_solve
from period_core import draws
from gram_engine import simulate_one
from gramaudit_sigma_fit import (CASES,FEATS,BS,TRAIN,TEST,MAIN,REPS,init,student,
                                 build,select,matrix,gram)
from gramaudit_sigma_results import load_all,describe,holm


def observed_test(K,m,la,W,seed):
    def batch(key):
        d=draws(BS,K,m,key)
        t=np.random.default_rng(key+1).uniform(-1.,1.,BS)
        y=[simulate_one(d,m,s*t,la/K,False,False)[0]for s in (1.,-1.)]
        f,g=zip(*(student(u,m,la,W)for u in y))
        return dict(f=np.stack(f,axis=1),g=np.stack(g,axis=1),labels=np.stack([t,-t],axis=1))
    vals=[batch(seed+20+5*j)for j in range(TEST//BS)]
    return {k:np.concatenate([v[k]for v in vals])for k in vals[0]}


def solve(train,test,b):
    A=matrix(train['f'])[0]
    R=cho_solve(cho_factor(A),np.eye(len(A)))
    H=R@gram(test['f'])@R
    n=len(train['f'])
    def delta(x):
        return b*b*np.sum(x*(x@H))/(n*n)
    def risk(q):
        v=-(R@q.mean(0))
        pred=b*(test['g']+test['f']@v)
        return np.mean((pred-test['labels'])**2)
    row={}
    for j in ('64','128'):
        q=train['q'+j]
        a=.5*(q[:,0]+q[:,1])
        c=.5*(q[:,2]+q[:,3])
        d=.5*(q[:,0]-q[:,1])
        e=.5*(q[:,2]-q[:,3])
        row['known'+j]=risk(q[:,0])
        row['first'+j]=risk(a)
        row['anti'+j]=.5*(risk(a)+risk(c))
        row['gain'+j]=.5*(delta(d)+delta(e))
        row['gap'+j]=.5*delta(a-c)
    row['primary128']=row['anti128']-row['anti64']+row['gain128']
    row['primaryiid']=.5*(row['gain64']-row['gap64'])
    return row


def run(worker):
    rows=[]
    tic=time.perf_counter()
    for i,(K,m,la) in enumerate(CASES):
        if i%2!=worker:continue
        for j in range(REPS):
            seed=MAIN+i*6000+j*120
            W=init(seed+100)
            train=build(K,m,la,W,seed)
            test=observed_test(K,m,la,W,seed)
            for feat,index in FEATS.items():
                out=solve(select(train,index),select(test,index),la/np.sqrt(K))
                rows.append(dict(i=i,rep=j,seed=seed,K=K,m=m,la=la,feature=feat,**out))
        save('gramaudit_sigma_direct_'+str(worker),rows)
        print(i,len(rows),round(time.perf_counter()-tic,1),flush=True)


def summary():
    old,seeds=load_all()
    def key(z):
        return tuple(z[k]for k in ('i','feature','rep'))
    new=table('gramaudit_sigma_direct_0')+table('gramaudit_sigma_direct_1')
    verify={key(z):z for z in new}
    assert len(new)==len(verify)==len(old)
    err=0.
    for v in old:
        y=verify[key(v)]
        for a,b in (('raw_k64','known64'),('raw_k128','known128'),('raw_a64','first64'),
                    ('primaryiid','primaryiid'),('gain128','gain128')):
            err=max(err,abs(float(v[a])-float(y[b])))
    assert err<1.e-10,err
    rows=[]
    for i,(K,m,la)in enumerate(CASES):
        for feat in FEATS:
            z=[v for v in old if int(v['i'])==i and v['feature']==feat]
            for method,metric in (('k128','primary128'),('iid64','primaryiid')):
                tested=np.array([float(verify[key(v)][metric])for v in z])
                cv=np.array([float(v[metric])for v in z])
                raw=np.array([float(v['raw_'+method])-float(v['raw_a64'])for v in z])
                dist=describe(tested)
                direct=describe(raw)
                check=describe(tested-cv)
                row=dict(i=i,K=K,m=m,la=la,feature=feat,method=method,reps=REPS,
                         **dist,cv=cv.mean(),cv_se=cv.std(ddof=1)/np.sqrt(REPS),
                         direct=raw.mean(),direct_se=direct['se'],direct_wins=direct['wins'],
                         direct_p=direct['p_t'],direct_sign=direct['p_sign'],
                         check_p=check['p_t'],max_replay=err)
                rows.append(row)
    for key0 in ('p_t','p_sign','direct_p','direct_sign','check_p'):holm(rows,key0)
    for method in ('k128','iid64'):
        g=[r for r in rows if r['method']==method]
        print(method,sum(v['p_t_holm']<.05 and v['gain']>0. for v in g),
              sum(v['p_sign_holm']<.05 and v['wins']>v['losses']for v in g),
              sum(v['direct_p_holm']<.05 for v in g),min(v['check_p_holm'] for v in g),err)
    save('gramaudit_sigma_direct',rows)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(int(sys.argv[1]))
