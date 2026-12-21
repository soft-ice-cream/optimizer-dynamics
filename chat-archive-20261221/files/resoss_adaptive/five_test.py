"""Independent finite-epsilon graph repeats. One score per edge and release, no test labels in inference."""
from five_plan import *
from scipy.stats import rankdata,ttest_1samp,binomtest
import paired_stats as ps

def batch_generate(i,j,u,batch=128):
    s=test_seed(i,j,u)
    c,J,beta=SETTINGS[j]
    eps=EPS[c];n=NODES;prior=PRIORS[i]
    graph=npy.bernoulli(DRAWS,n,s+30000)
    target=graph[(slice(None),)+npy.edge_indices(n)]
    for offset in range(0,DRAWS*J,batch):
        m=min(batch,DRAWS*J-offset)
        pos=np.arange(offset,offset+m)//J
        q=s+(offset//batch)*10
        assert q+3<s+30000
        p=ff.components(m,n,q,eps,prior)
        atoms=npy.randoms(p,q+1)
        y=npy.integrate(p,atoms,graph[pos],beta/eps)[0]
        yield y.reshape(-1,npy.T,npy.P),target
def simulate(i,j,u):
    batches=list(batch_generate(i,j,u))
    return np.concatenate([x for x,t in batches]),batches[0][1]
def predict_all(y,k,i,j,u,batch=2048):
    c,J,_=SETTINGS[j]
    h=get(trainfile(i,c,u,k)) if k in METHODS else None
    def score(z):
        m,g=predict(z,k,PRIORS[i],EPS[c],h)
        return npy.edge_score(m.reshape(-1,NODES,m.shape[-1]),g.reshape(-1,NODES,g.shape[-1]))
    return np.concatenate([score(y[b:b+batch*NODES])for b in range(0,len(y),batch*NODES)]).reshape(len(y)//NODES//J,J,-1).sum(1)
def generate(i,j,u):
    f=scorefile(i,j,u)
    if f.exists():return
    c,J,beta=SETTINGS[j]
    t=time.perf_counter()
    y,target=simulate(i,j,u)
    time_data=time.perf_counter()-t
    keys=[*REFERENCE,*METHODS]
    scores=[];cost=[]
    for k in keys:
        s=time.perf_counter()
        z=predict_all(y,k,i,j,u)
        scores.append(z);cost.append(time.perf_counter()-s)
    z=np.stack(scores)
    assert z.shape==(len(keys),DRAWS,NODES*(NODES-1)//2) and np.isfinite(z).all()
    save_to(f,dict(keys=keys,logit_direction=z,labels=target.astype('uint8'),seconds=cost,
            sim_seconds=time_data,seed=test_seed(i,j,u),eps=EPS[c],prior=PRIORS[i],J=J,beta=beta))
    print('test',PRIORS[i],j,u,round(time.perf_counter()-t,2),flush=True)
def auc(y,z):
    labels=y.reshape(-1)>0
    a=rankdata(z.ravel())
    n=labels.sum();m=len(labels)-n
    return (a[labels].sum()-.5*n*(n+1))/(m*n)
def summarize():
    out=[];avgs=[];comparisons=[]
    for i,prior in enumerate(PRIORS):
        for j,(c,J,beta) in enumerate(SETTINGS):
            tag=dict(prior=prior,setting=j,eps=EPS[c],J=J,beta=beta)
            x={};times={}
            for u in range(REPS):
                z=get(scorefile(i,j,u))
                assert float(z['beta'])==beta and z['seed']==test_seed(i,j,u)
                for k,s,t in zip(z['keys'].tolist(),z['logit_direction'],z['seconds']):
                    a=auc(z['labels'],s)
                    x.setdefault(k,[]).append(a)
                    times.setdefault(k,[]).append(t)
                    out.append(dict(**tag,rep=u,key=k,auc=a,seconds=t,
                                    trainseed=seed(i,c,u)if k in METHODS else '',testseed=test_seed(i,j,u)))
            for k,v in x.items():
                p,l,h=ci(v);us=np.median(times[k])*1.e6/(DRAWS*NODES*J)
                avgs.append(dict(**tag,key=k,auc=p,lo=l,hi=h,us_per_node=us))
            for key,other in COMPARISONS:
                d=np.array(x[key])-np.array(x[other])
                v,l,h=ci(d)
                p=ttest_1samp(d,0.).pvalue if d.std()>1.e-14 else float(abs(v)<1.e-14)
                wins=int(np.sum(d>0));nz=int(np.count_nonzero(d))
                comparisons.append(dict(**tag,key=key,other=other,delta=v,lo=l,hi=h,p=p,wins=wins,nz=nz,
                         sign=binomtest(wins,nz).pvalue if nz else 1.,primary=1,holm='',holm_sign=''))
            print(prior,j,{k:round(float(np.mean(v)),4)for k,v in x.items()},flush=True)
    assert ps.adjust(comparisons)==88
    b=[dict(primary=1,p=x['sign'])for x in comparisons]
    assert ps.adjust(b)==88
    for x,y in zip(comparisons,b):x['holm_sign']=y['holm']
    save('five_test',out);save('five_means',avgs);save('five_compare',comparisons)
def main():
    # An optional command line list may be used to schedule disjoint settings.
    order=[1,2,3,0] if len(sys.argv)==1 else [int(x)for x in sys.argv[1:]]
    assert all(j in range(4)for j in order)
    for j in order:
        for u in range(REPS):
            for i in range(2):generate(i,j,u)
    if len(order)==4 or not order:summarize()
if __name__=='__main__':main()
