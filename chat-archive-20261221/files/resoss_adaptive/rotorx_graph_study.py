"""New independent trials of covariance-response regression, with strong controls."""
from rotorx_graph_learn import *
from scipy.stats import binomtest
from rotorx_report import holm,confidence
CASES=(('white',.01,.04,'mixed'),('colored',.01,.2,'mixed'),('colored',.06,.15,'mixed'),
       ('window',.03,.15,'mixed'),('white',.015,.1,'action'),('colored',.015,.1,'action'),
       ('colored',.015,.3,'action'),('colored',.06,.15,'action'),('improper',.01,.35,'action'))
SIZES=(1024,4096)
REPEATS=48
NETS=('aggregate_loose','full_balanced','full_white','centered','physical','phase_graph_coherent',
      'phase_physical_coherent','interleaved_coherent','interleaved_power')
PRIMARY=('zero','single','raw','centered','physical','nocorrection','channel','bias_plugin',
         'physical_fit','ordinary_fit','full_white','direct_balanced','full_balanced','full_fast',
         'full_common','phase','phase_physical','phase_physical_coherent','phase_physical_power',
         'interleaved','interleaved_power','interleaved_coherent','phase_graph_coherent',
         'phase_graph_power','phase_graph','pca_phase','net_aggregate_loose')
SECONDARY=tuple('net_'+k for k in NETS[1:])+('aggregate_loose',)
FOCUS={'aggregate_loose':PRIMARY,'net_aggregate_loose':SECONDARY}
def additional(x,y,m):
    def projected(u):
        # Dominant spatial mode estimated from the same observations.
        gram=u.transpose(0,2,1).conj()@u
        _,a=np.linalg.eigh(gram)
        return unit(u@a[:,:,-1:])
    def norm(u):
        p=np.linalg.norm(u,axis=2,keepdims=True)
        return u/np.maximum(p,1.e-14)
    def power(u):return np.mean(np.sum(abs(u)**2,axis=2),axis=1)
    def coherent(u):return abs(links(u,1).sum(2).mean(1))
    def z(a,b):
        cells=graph.design(m)[0]
        weights0=graph.weights_graph(m)
        result=np.zeros(len(a))
        for k in np.unique(cells[:,1]):
            sel=cells[:,1]==k
            l=k+2*m-2
            X=links(a,l).sum(2)
            Y=links(b,abs(k)).sum(2)
            if k<0:Y=Y.conj()
            X-=X.mean(1,keepdims=True);Y-=Y.mean(1,keepdims=True)
            i,j=cells[sel,2:].T
            result+=(X[:,i]*Y[:,j+min(k,0)].conj()).real@weights0[sel]
        return result
    d=z(norm(x),norm(y))
    r=z(projected(x),projected(y))
    w=coherent(x)*coherent(y)
    return dict(phase_graph=d,phase_graph_power=d*power(x)*power(y),
             phase_graph_coherent=d*w,pca_phase=r*w)
def observe_new(n,m,q,noise,law,kind,sign,seed):
    rng=np.random.default_rng(seed)
    observations=[]
    for sl in parts(n,256):
        u,x,y=sample(sl.stop-sl.start,m,rng,q,noise,law,sign,kind)
        observations.append(dict(u=u,**rivals(x,y,m),**additional(x,y,m)))
    v=mixed(observations)
    u=v.pop('u')
    C=v.pop('response')
    for mode in ('physical_fit','ordinary_fit','flat_fit'):v[mode]=old.crossfit(C,m,H,mode)
    C=v.pop('full')
    v['aggregate']=old.crossfit(C,m,H,'ordinary_fit')
    v['aggregate_loose']=old.crossfit(C,m,H,'flat_fit')
    if not np.isfinite(np.array(list(v.values()))).all():raise ArithmeticError
    return u,v
def train(n,m,j,idx,net=True):
    law,q,noise,kind=CASES[j]
    sign=2*(idx%2)-1
    seed=2316500000+100000*(m-2)+10000*SIZES.index(n)+100*j+idx
    u,v=observe_new(n,m,q,noise,law,kind,sign,seed)
    # Learn all readouts using the observations before any population risk.
    z=fit(u,v,kind,NETS if net else(),seed)
    actual=truth(NODES,q,m,sign,law,kind)
    return dict(n=n,m=m,case=j,law=law,q=q,noise=noise,kind=kind,seed=seed,sign=sign,
       **{k:MASS@((p-actual)**2)for k,p in z.items()})
def path(n,m,j):return SAVE/f'graph_study_{n}_{m}_{j}.npz'
def run(worker=0,total=1):
    serial=0;SAVE.mkdir(exist_ok=True)
    for n in SIZES:
        for j in range(len(CASES)):
            for m in (2,3,4):
                serial+=1
                dest=path(n,m,j)
                if (serial-1)%total!=worker or dest.exists():continue
                start=time.perf_counter()
                v=[train(n,m,j,i)for i in range(REPEATS)]
                names=list(v[0])[9:]
                scores=np.array([[r[k]for k in names]for r in v])
                assert np.isfinite(scores).all()and np.min(scores)>=0.
                archive(dest,dict(names=names,risks=scores,seeds=[r['seed']for r in v],
                                  seconds=time.perf_counter()-start,n=n,m=m,case=j),True)
                print(n,m,j,round(time.perf_counter()-start,1),flush=True)
def report():
    means=[];scores=[];tests={k:[]for k in FOCUS};duration=[]
    for n in SIZES:
        for j,(law,q,noise,kind)in enumerate(CASES):
            for m in (2,3,4):
                z=load(path(n,m,j));a=z['risks'];names=list(z['names'])
                p=dict(n=n,m=m,case=j,law=law,q=q,noise=noise,kind=kind)
                assert int(z['n'])==n and int(z['m'])==m and int(z['case'])==j
                assert a.shape==(REPEATS,len(names))and len(names)==len(set(names))
                duration.append(dict(**p,seconds=float(z['seconds'])))
                for i,v in enumerate(a):
                    seed=2316500000+100000*(m-2)+10000*SIZES.index(n)+100*j+i
                    assert seed==z['seeds'][i]
                    scores.append(dict(**p,seed=seed,sign=2*(i%2)-1,**dict(zip(names,v))))
                for name,x in zip(names,a.T):
                    means.append(dict(**p,key=name,runs=len(x),risk=x.mean(),risk_sd=x.std(ddof=1),
                         median=np.median(x),high=np.quantile(x,.95),risk_plus=x[1::2].mean(),risk_minus=x[::2].mean()))
                for key,competitors in FOCUS.items():
                    x=a[:,names.index(key)]
                    for k in competitors:
                        y=a[:,names.index(k)];d=y-x
                        lo,hi=confidence(d);w=int(np.sum(d>0.));l=int(np.sum(d<0.))
                        value=binomtest(w,w+l).pvalue if w+l else 1.
                        tests[key].append(dict(**p,key=key,other=k,runs=len(x),mean=x.mean(),alt=y.mean(),
                           delta=d.mean(),percent=100.*d.mean()/y.mean(),wins=w,losses=l,
                           lo=lo,hi=hi,p=value,holm='',direction=''))
    for k,v in [('means',means),('scores',scores),('times',duration)]:write('graph_'+k,v)
    for label,v in tests.items():
        holm(v)
        for a in v:
            s=int(np.sign(a['wins']-a['losses']))
            a['direction']='uncertain'if a['holm']>=.05 else ('discordant'if s*a['delta']<=0. else 'win'if s>0 else'loss')
        print(label,len(v),{k:sum(r['direction']==k for r in v)for k in ('win','loss','discordant','uncertain')},flush=True)
        write('graph_'+label+'_contrasts',v)
if __name__=='__main__':
    if 'report'in sys.argv:report()
    else:
        run(*map(int,sys.argv[1:]))
        if len(sys.argv)==1:report()
