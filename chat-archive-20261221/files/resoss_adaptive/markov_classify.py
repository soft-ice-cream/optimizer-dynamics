"""Supplementary continuous posterior samples and local, held-out C2ST checks."""
from markov_sampler import *
from period_store import dump,load
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings
CASES=[(r,T)for r in range(5)for T in (1,10,100)]
def seed0(r,T):return 3992000000+100000*r+20000*(1,10,100).index(T)
def path(r,T):return ROOT/'markov_draws'/f'samples_{r}_{T}.npz'
def collect(r,T,n=1024):
    fn=path(r,T)
    if fn.exists():return
    b=weights(10000,r)
    seed=seed0(r,T)
    _,xs=sample(seed,10,T)
    logs=[];u={}
    for i,x in enumerate(xs):
        for j,k in enumerate(('N','O','G','P','actual','reference','actual_null','reference_null')):
            name=k.removesuffix('_null')
            s=seed+100*i+1+j
            model=b.get(name,name)
            y,q=standalone(x,model,n,s)
            logs.append(dict(r=r,T=T,i=i,key=k,seed=s,n=n,**q))
            u.setdefault(k,[]).append(y)
    dump(fn,dict(seed=seed,x=xs,samples={q:np.stack(z)for q,z in u.items()}))
    save(f'markov_sampler_diag_{r}_{T}',logs)
def score(a,b,s):
    X=np.vstack([a,b])
    y=np.repeat([0,1],len(a))
    g=StratifiedKFold(n_splits=5,shuffle=True,random_state=s)
    right=[];steps=0;hits=0
    for j,(i,o)in enumerate(g.split(X,y)):
        scale=StandardScaler().fit(X[i])
        clf=MLPClassifier(hidden_layer_sizes=(20,20),activation='relu',solver='adam',
                          max_iter=250,early_stopping=True,random_state=s+j+1)
        with warnings.catch_warnings(record=True)as w:
            warnings.simplefilter('always',ConvergenceWarning)
            clf.fit(scale.transform(X[i]),y[i])
            for msg in w:
                if issubclass(msg.category,ConvergenceWarning):hits+=1
                else:raise msg.message
        steps+=clf.n_iter_
        right.extend((clf.predict(scale.transform(X[o]))==y[o]).tolist())
    return np.mean(right),steps,hits
def c2st(r,T,first=0,last=10):
    seed=seed0(r,T)
    draw=load(path(r,T))
    assert int(draw['seed'])==seed
    v=draw['samples']
    for j,key in enumerate(('actual','reference')):
        for i in range(first,last):
            fn=f'markov_classifier_{r}_{T}_{i}_{key}'
            if (ROOT/(fn+'.csv')).exists():continue
            s=seed+4000+i*100+20*j
            rows=[]
            for m in ('N','O','G','P','null'):
                k=m if m!='null'else key+'_null'
                for f in (0,1):
                    a,b=v[key][i],v[k][i]
                    if f:a=abs(a);b=abs(b)
                    value,steps,hits=score(a,b,s)
                    rows.append(dict(r=r,T=T,obs=i,ref=key,key=m,folded=f,acc=value,steps=steps,hits=hits,seed=s))
            save(fn,rows)
def run(worker,total):
    t=time.perf_counter()
    for j,(r,T)in enumerate(CASES):
        if j%total==worker:
            collect(r,T)
            print('draw',r,T,time.perf_counter()-t,flush=True)
    for j,(r,T)in enumerate(CASES):
        if j%total==worker:
            c2st(r,T)
            print('class',r,T,time.perf_counter()-t,flush=True)
def report():
    diag=[];rec=[]
    for r,T in CASES:
        diag.extend(table(f'markov_sampler_diag_{r}_{T}'))
        for i in range(10):
            for k in ('actual','reference'):
                rec.extend(table(f'markov_classifier_{r}_{T}_{i}_{k}'))
    assert len(diag)==1200 and len(rec)==3000
    assert len(set(int(d['seed'])for d in diag))==len(diag)
    assert len(set((d['r'],d['T'],d['obs'],d['ref'],d['key'],d['folded'])for d in rec))==len(rec)
    print('max it',sum(int(d['hits'])for d in rec))
    for c in ('accept','ess','initial','maxweight'):
        x=np.array([float(u[c])for u in diag])
        print(c,x.min(),x.mean(),x.max())
    out=[]
    for name in ('actual','reference'):
        for f in (0,1):
            for T in (1,10,100):
                dest=[]
                for m in ('N','O','G','P','null'):
                    scores=[a for a in rec if a['ref']==name and a['key']==m and a['folded']==str(f)and a['T']==str(T)]
                    assert len(scores)==50
                    a=np.array([float(b['acc'])for b in scores]).reshape(5,10).mean(1)
                    mean,lo,hi=ci(a)
                    out.append(dict(ref=name,folded=f,T=T,key=m,acc=mean,lo=lo,hi=hi,min=a.min(),max=a.max()))
                    dest.append(round(mean,5))
                print(name,f,T,dest)
    save('markov_sampler_diagnostics',diag);save('markov_classifier_runs',rec);save('markov_classifier_means',out)
if __name__=='__main__':
    if len(sys.argv)>1:run(*map(int,sys.argv[1:]))
    else:report()
