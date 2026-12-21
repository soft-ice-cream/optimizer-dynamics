"""Learning which conditional responses need denser angular evaluation.

All decisions use only visible conditions, or the first 11 of the evaluations
already counted by each candidate policy. Scores and final states are targets.
"""
from curve_data import *
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.special import expit
from scipy.stats import spearmanr
BATCH=512
UNIT=(LEVELS-11)//10
POLICIES=['v','peak','probe','raw_nn','slow_nn','probe_nn','joint_nn','joint_tree',
          'polar_nn','shape_nn','micro_nn','slow_tree']
def target(err,power):
    if power=='ln':return np.mean(np.log(1.e-10+abs(err[:,:4])),1)
    w=np.array([1.,5.,25.,125.])
    f=abs(err[:,:4])*w
    if power=='soft':return np.log1p(np.mean(f,axis=1)/1.e-4)
    if power=='tail':return np.log1p(np.max(f,axis=1)/1.e-3)
    raise ValueError(power)
def covariates(dataset,policy):
    x=dataset['X'];p=dataset['C']
    if policy=='v':return x[:,28]
    if policy=='peak':return x[:,25]
    if policy=='probe':return p[:,4]
    if policy=='raw_nn':return x[:,12:23]
    shape=np.column_stack((moments(x),x[:,1:12],x[:,18:25]))
    if policy in ('slow_nn','slow_tree'):return shape
    if policy=='polar_nn':return np.column_stack((x[:,1:12],x[:,18:23]))
    if policy=='shape_nn':return moments(x)
    if policy=='micro_nn':
        x=dataset['Xp']
        return np.column_stack((moments(x),x[:,1:12],x[:,18:25]))
    q=np.log(p+1.e-8)
    if policy=='probe_nn':return q
    if policy in ('joint_nn','joint_tree'):return np.column_stack((q,shape))
    raise KeyError(policy)
def train_nn(x,y,seed):
    v=StandardScaler().fit(x)
    X=np.clip(v.transform(x),-6.,6.)
    mu=y.mean();scale=y.std()
    m=MLPRegressor(hidden_layer_sizes=(24,12),activation='relu',solver='adam',alpha=.01,batch_size=256,
                   learning_rate_init=.003,random_state=seed,max_iter=300,early_stopping=True,
                   n_iter_no_change=16,tol=.00005)
    m.fit(X,(y-mu)/scale)
    b={'mean':v.mean_,'std':v.scale_,'steps':m.n_iter_,'mu':mu,'scale':scale}
    for j,(w,u)in enumerate(zip(m.coefs_,m.intercepts_)):
        b['W'+str(j)]=w
        b['B'+str(j)]=u
    err=abs(m.predict(X)*scale+mu-predict_nn(x,b)).max()
    assert err<1.e-9
    b['check']=err
    return b
def predict_nn(x,b):
    a=np.clip((x-b['mean'])/b['std'],-6.,6.)
    for j in range(3):
        a=a@b['W'+str(j)]+b['B'+str(j)]
        if j<2:a=np.maximum(a,0.)
    return a[:,0]*b['scale']+b['mu']
def train_tree(x,y,seed):
    g=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,
            random_state=seed,early_stopping=True)
    g.fit(x,y)
    nodes=[]
    for h in g._predictors:
        a=h[0].nodes
        assert not a['is_categorical'].any()
        u=np.column_stack([a[k]for k in ('is_leaf','feature_idx','num_threshold','left','right','value')])
        nodes.append(u)
    z=np.zeros((len(nodes),max(map(len,nodes)),6))
    for j,a in enumerate(nodes):z[j,:len(a)]=a
    p=dict(offset=g._baseline_prediction.item(),trees=z,steps=len(z))
    v=abs(predict_tree(x,p)-g.predict(x)).max()
    assert v<1.e-8
    p['check']=v
    return p
@njit
def traverse(x,forest,offset):
    out=np.full(len(x),offset)
    for i in range(len(x)):
        for j in range(len(forest)):
            v=forest[j]
            p=0
            while v[p,0]<.5:
                k=int(v[p,1])
                p=int(v[p,3]if x[i,k]<=v[p,2]else v[p,4])
            out[i]+=v[p,5]
    return out
def predict_tree(x,b):
    return traverse(x,b['trees'],float(b['offset']))
def rank_values(u,k,model):
    x=covariates(u,k)
    if k.endswith('_tree'):return predict_tree(x,model)
    if k.endswith('_nn'):return predict_nn(x,model)
    return x
def assign(score,counts):
    order=np.argsort(-score,kind='stable')
    a=np.empty(len(score),dtype=int)
    a[order]=np.repeat(np.arange(len(counts)),counts)[::-1]
    assert LEVELS[a].sum()==len(a)*21
    return a
@njit
def solve(loss,units,allowed):
    n,k=loss.shape
    cost=np.full((allowed+1,k),np.inf)
    cost[0,k-1]=0.
    pred=np.full((n,allowed+1,k),-1,np.int8)
    for i in range(n):
        nxt=np.full_like(cost,np.inf)
        for b in range(allowed+1):
            m=np.inf;r=-1
            for j in range(k-1,-1,-1):
                if cost[b,j]<m:m=cost[b,j];r=j
                v=b+units[j]
                if v<=allowed:
                    nxt[v,j]=m+loss[i,j]
                    pred[i,v,j]=r
        cost=nxt
    j=np.argmin(cost[allowed])
    total=cost[allowed,j]
    z=np.zeros(k,dtype=np.int64)
    b=allowed
    for i in range(n-1,-1,-1):
        z[j]+=1
        p=pred[i,b,j]
        b-=units[j]
        j=p
    return z,total
def fit_counts(v):
    loss=np.mean([abs(r['error'][np.argsort(-s,kind='stable')])for r,s in v],axis=0)
    z,cost=solve(loss,UNIT,BATCH)
    assert z.sum()==BATCH and z@UNIT==BATCH
    value=np.mean([abs(r['error'][np.arange(BATCH),assign(s,z)]).mean() for r,s in v])
    assert abs(cost/BATCH-value)<1.e-9
    return z,value
def row(k,r,n):
    p=load(pathcurve(k,r))
    assert int(p['s'])==source(k,r) and n<=int(p['n'])
    out={key:q[:n]for key,q in p.items()if q.ndim>0}
    with np.load(testpath(k,r) if k in GROUPS else samplepath(k,r),allow_pickle=False)as w:
        assert np.array_equal(out['X'],w['b__X'][:n])
        out['Xp']=w['b__Xphysical'][:n]
    return out
def train():
    a=join([row(k,r,768)for k in TRAIN_KEYS for r in range(4)])
    b=[row(k,r,BATCH) for k in TRAIN_KEYS for r in (4,5)]
    r0=np.mean([abs(q['error']).mean(0)for q in b],0)
    print('fixed',r0,flush=True)
    trials=[];selected=[]
    for policy in POLICIES:
        X=covariates(a,policy)
        best=1.e20;w=None
        for objective in (('ln','soft','tail')if X.ndim>1 else ['none']):
            s=4091000000
            if policy.endswith('_nn'):u=train_nn(X,target(a['error'],objective),s)
            elif policy.endswith('_tree'):u=train_tree(X,target(a['error'],objective),s)
            else:u={}
            pairs=[(q,rank_values(q,policy,u))for q in b]
            z,d=fit_counts(pairs)
            score=dict(policy=policy,objective=objective,mae=d,rel=d/r0[1],check=u.get('check',0.),
                        steps=u.get('steps',0),**{'M'+str(i):n for i,n in zip(LEVELS,z)})
            trials.append(score)
            print(policy,objective,'%.8f'%d,'%.4f'%(d/r0[1]),z,flush=True)
            if d<best:
                w=dict(u,objective=objective,policy=policy,counts=z)
                best=d
                chosen=score
        selected.append(chosen)
        dump(ROOT/'curve_models'/f'{policy}.npz',w)
    save('curve_learning_dev',trials)
    save('curve_learning_selection',selected)
def policies():
    p={k:load(ROOT/'curve_models'/f'{k}.npz')for k in POLICIES}
    for k,m in p.items():
        assert str(m['policy'])==k and m['counts'].sum()==BATCH and m['counts']@UNIT==BATCH
    return p
if __name__=='__main__':train()
