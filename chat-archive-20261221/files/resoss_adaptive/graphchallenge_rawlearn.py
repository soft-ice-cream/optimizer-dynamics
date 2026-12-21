"""Fresh challenge for a small learned correction of a strong displacement model.
All training waveforms and labels arise from measured free records, independent
random bits, and one joint conditional draw per singleton. No graph data in fit.
"""
from graphchallenge_joint import synthesize_joint
from graphchallenge_rawmix import *
from graphchallenge_residual import context,terms,solve_l2
from graphchallenge_tensor import evaluate
from paired_stats import adjust
from scipy.stats import binomtest,ttest_1samp
import node_physics as phy
KEYS=('raw','raw97','two','eight')
CHECKS=(('two','raw'),('two','raw97'),('eight','raw'),('eight','raw97'),('eight','two'))
N=16
BATCH=1024
DIR=ROOT/'graphchallenge_rawlearn_locked'
def seed(u,i):return 1897000000+120000*u+25000*i
def path(u,i):return DIR/f'{u:02}_{i}.npz'
def embed(y,cal):
    out=[];ref=[]
    for a in range(0,len(y),96):
        q=tables(y[a:a+96],cal)[:,:,None]
        out.append(terms(q))
        ref.append(evaluate(q,.97))
    h=np.concatenate(out)
    return context(y)[...,:3],h,np.concatenate(ref)
def synth(tr,cal,s):
    A=phy.bernoulli(len(tr),tr.shape[1],s)
    y=np.concatenate([synthesize_joint(tr[j:j+96],A[j:j+96],cal,s+100+j//96)
                        for j in range(0,len(tr),96)])
    return y,A
def diffs(H,A):
    b,n=H.shape[:2]
    j=pairs(n)[0]
    i=np.arange(n)[:,None]
    mask=1<<np.arange(n-1)
    z=(A[:,i,j].astype(int)*mask).sum(-1)
    u=np.arange(b)[:,None,None]
    p=z[:,:,None]|mask;m=z[:,:,None]&(~mask)
    return H[u,i,p]-H[u,i,m]
def norm(z,cfg):
    x=np.clip((z-cfg['loc'])/cfg['sd'],-4.,4.)
    return np.concatenate([np.ones((*z.shape[:2],1)),x],-1)
def train(tr,cal,s,ridge=.1):
    y,A=synth(tr,cal,s)
    z,H,_=embed(y,cal)
    cfg=dict(loc=z.mean((0,1)),sd=np.maximum(z.std((0,1)),1.e-8))
    D=diffs(H,A)
    x=norm(z,cfg)
    n=y.shape[1];i,j=np.triu_indices(n,1)
    a=x[:,i,:,None]*D[:,i,j-1,None,:]+x[:,j,:,None]*D[:,j,i,None,:]
    offset=a[:,:,0,0].ravel()
    target=A[:,i,j].ravel()
    for p,key in ((1,'two'),(4,'eight')):
        beta,_=solve_l2(a[:,:,:p].reshape(len(target),2*p),target,offset,ridge)
        cfg[key]=beta.reshape(p,2)
    return cfg
def corrected(z,H,cfg,kind='eight'):
    w=cfg[kind]
    coeff=norm(z,cfg)[...,:len(w)]@w
    coeff[:,:,0]+=1.
    return (H*coeff[:,:,None,:]).sum(-1)
def predict(y,cal,cfg):
    z,H,E=embed(y,cal)
    n=y.shape[1]
    return [fastbp(x,n)for x in (H[...,0],E,corrected(z,H,cfg,'two'),corrected(z,H,cfg,'eight'))]
def one(u,i):
    if path(u,i).is_file():return
    tic=time.perf_counter()
    tr,y,t=observations(i,start=seed(u,i)-50000*i,ntr=BATCH,ntest=BATCH)
    cal=calibration(tr)
    cfg=train(tr,cal,seed(u,i)+17000)
    preds=predict(y,cal,cfg)
    matrix=np.array([list(metric(t,w).values())for w in preds])
    losses=np.stack([np.logaddexp(0.,w*(1.-2.*t)).mean(1)for w in preds],1)
    dt=time.perf_counter()-tic
    np.savez(path(u,i),matrix=matrix,loss=losses,seed=seed(u,i),u=u,i=i,keys=KEYS,seconds=dt,**cfg)
    print(u,i,round(dt,2),[round(float(a),6)for a in matrix[:,0]],flush=True)
def report():
    rows=[];means=[];tests=[];weights=[]
    for i in range(4):
        for u in range(N):
            x=load(path(u,i))
            assert int(x['seed'])==seed(u,i) and list(x['keys'])==list(KEYS)
            assert np.allclose(x['matrix'][:,0],x['loss'].mean(0),atol=1.e-12,rtol=0.)
            for k,v in zip(KEYS,x['matrix']):
                rows.append(dict(i=i,u=u,seed=seed(u,i),key=k,loss=v[0],auc=v[1],acc=v[2],sec=x['seconds'].item()))
            weights.append(dict(i=i,u=u,**{k+'_'+str(j):v for k in KEYS[2:]for j,v in enumerate(x[k].ravel())}))
        for met in ('loss','auc','acc'):
            def get(k):return np.array([x[met]for x in rows if x['i']==i and x['key']==k])
            for k in KEYS:
                m,l,h=ci(get(k));means.append(dict(i=i,key=k,metric=met,mean=m,lo=l,hi=h))
            for k,ref in CHECKS:
                d=(get(ref)-get(k))*(1 if met=='loss'else -1)
                m,l,h=ci(d);w=int(np.sum(d>0.));n=int(np.sum(d!=0.))
                tests.append(dict(i=i,key=k,ref=ref,metric=met,delta=m,lo=l,hi=h,wins=w,
                                  n=n,p=ttest_1samp(d,0.).pvalue,sign=binomtest(w,n).pvalue if n else 1.,
                                  primary=int(met=='loss'),holm='',holm_sign=''))
    assert adjust(tests)==20
    alt=[dict(a,p=a['sign'])for a in tests];assert adjust(alt)==20
    for a,b in zip(tests,alt):a['holm_sign']=b['holm']
    for k,v in [('seeds',rows),('means',means),('tests',tests),('params',weights)]:save('graphchallenge_rawlearn_'+k,v)
    for a in tests:
        if a['primary']:
            print(a['i'],a['key'],a['ref'],*[round(float(a[k]),7)for k in ('delta','lo','hi','wins','holm','holm_sign')])
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if sys.argv[1:] and sys.argv[1]=='report':report()
    else:
        q,n=(0,1)if len(sys.argv)<2 else map(int,sys.argv[1:])
        for u in range(N):
            if u%n==q:
                for i in (1,3,0,2):one(u,i)
