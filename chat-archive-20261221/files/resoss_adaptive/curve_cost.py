"""Allocate a fixed number of physics evaluations as a multiple-choice knapsack.
All weights are exported as plain arrays. The endpoint is never a feature.
"""
from curve_refined import *
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from itertools import product
NAMES=['raw','slow','probe','spectrum','combined']
RULES=['peak','rough','visible']
def cost_path(name):return ROOT/'curve_price_models'/f'cost_{name}.npz'
def bundle(k,r):
    x=load(path2(k,r))
    assert int(x['seed'])==source(k,r) and x['error'].shape==(BATCH,5)
    return {k:y for k,y in x.items()if y.ndim>0}
@njit
def optimal(loss,units,budget):
    n,k=loss.shape
    back=np.full((n,budget+1),-1,np.int8)
    p=np.full(budget+1,np.inf)
    p[0]=0.
    for i in range(n):
        a=np.full_like(p,np.inf)
        for j in range(k):
            c=units[j]
            for b in range(budget+1-c):
                v=p[b]+loss[i,j]
                if v<a[b+c]:
                    a[b+c]=v
                    back[i,b+c]=j
        p=a
    assigned=np.empty(n,np.int64)
    b=budget
    for i in range(n-1,-1,-1):
        j=back[i,b]
        if j<0:raise ValueError('unreachable budget')
        assigned[i]=j
        b-=units[j]
    return assigned,p[budget]
def inspect():
    rows=[]
    for n in range(1,8):
        z=np.random.default_rng(4102000000+n).uniform(size=(n,len(UNIT)))
        a,v=optimal(z,UNIT,n)
        b=min(sum(z[i,j]for i,j in enumerate(x)) for x in product(range(len(UNIT)),repeat=n) if sum(UNIT[j]for j in x)==n)
        assert abs(v-b)<1.e-10 and UNIT[a].sum()==n
        rows.append(dict(n=n,value=v,err=abs(v-b)))
    save('curve_price_check',rows)
def inputs(a,name):
    x=a['X']
    if name=='raw':return x[:,12:23]
    z=np.column_stack((moments(x),x[:,1:12],x[:,18:25]))
    if name=='slow':return z
    c=a['C']
    if name=='probe':return np.log(c[:,:8]+1.e-8)
    f=np.column_stack([np.log(c+1.e-7),np.maximum(c[:,8]-4.,0.),np.minimum(c[:,8],4.),x[:,18:23]])
    if name=='spectrum':return f
    if name=='combined':return np.column_stack([f,moments(x),x[:,1:12],x[:,23:25]])
    raise KeyError(name)
def fit(x,e,s,power):
    if power==0.:labels=np.log(e+1.e-9)
    else:labels=e**power
    mu=labels.mean(0);scale=labels.std(0)
    prep=StandardScaler().fit(x)
    z=np.clip(prep.transform(x),-6.,6.)
    m=MLPRegressor(hidden_layer_sizes=(32,16),learning_rate_init=.003,alpha=.01,batch_size=256,
        activation='relu',random_state=s,max_iter=500,early_stopping=True,n_iter_no_change=20,tol=.00005)
    m.fit(z,(labels-mu)/scale)
    u=dict(mean=prep.mean_,std=prep.scale_,mu=mu,scale=scale,steps=m.n_iter_,power=power)
    for j,(w,b)in enumerate(zip(m.coefs_,m.intercepts_)):
        u['W'+str(j)]=w;u['B'+str(j)]=b
    err=abs(run_net(x,u)-m.predict(z)*scale-mu).max()
    assert err<1.e-8
    u['check']=err
    return u
def run_net(x,u):
    z=np.clip((x-u['mean'])/u['std'],-6.,6.)
    for j in range(3):
        z=z@u['W'+str(j)]+u['B'+str(j)]
        if j<2:z=np.maximum(z,0.)
    return z*u['scale']+u['mu']
def forecast_error(a,name,u):
    p=float(u['power'])
    v=run_net(inputs(a,name),u)
    if p==0.:e=np.exp(np.clip(v,-25.,4.))
    else:e=np.maximum(v,0.)**(1./p)
    # Aligned 161-point mesh is treated as resolving the central region.
    return np.column_stack([e,np.zeros(len(v))])
def choose(a,name,u):
    if name in NAMES:
        e=forecast_error(a,name,u)
        j,_=optimal(e,UNIT,len(e))
        assert UNIT[j].sum()==len(j)
        return j
    x=a['X'];c=a['C']
    if name=='peak':
        rank=c[:,8];tie=np.log1p(c[:,4])
    elif name=='rough':
        rank=np.log1p(c[:,4]);tie=rank
    elif name=='visible':
        rank=x[:,28];tie=rank
    else:raise KeyError(name)
    # Spend 15 extra units each on crossings, then upgrade the hardest
    # remaining examples to 21 points using the same visible rank.
    z=np.where(rank>float(u['threshold']))[0]
    hard=z[np.argsort(-rank[z],kind='stable')[:len(x)//15]]
    level=np.zeros(len(x),int)
    level[hard]=4
    ids=np.flatnonzero(level==0)
    left=len(x)-15*len(hard)
    level[ids[np.argsort(-tie[ids],kind='stable')[:left]]]=1
    assert UNIT[level].sum()==len(x)
    return level
def train_prices():
    inspect()
    a=join([bundle(k,r)for k in TRAIN_KEYS for r in range(4)])
    b=[bundle(k,r)for k in TRAIN_KEYS for r in (4,5)]
    trials=[];selected=[]
    for name in RULES+NAMES:
        if name in RULES:
            vals={'peak':[3.7,3.9,4.,4.1,4.3,4.5,4.8,5.2,5.5],
              'rough':np.log1p([.1,.3,.5,.8,1.,1.5,2.,3.,5.]),
              'visible':np.log1p([.25,.5,1.,1.5,2.,3.,5.,10.,20.])}[name]
        else:vals=[0.,.1,.2,.35,.5]
        best=np.inf
        for v in vals:
            if name in RULES:u={'threshold':v}
            else:u=fit(inputs(a,name),abs(a['error'][:,:4]),4100000000,v)
            dif=[]
            counts=[]
            for g in b:
                j=choose(g,name,u)
                dif.append(abs(g['error'][np.arange(len(j)),j]))
                counts.append(np.bincount(j,minlength=5))
            avg=np.mean(dif)
            rec=dict(name=name,parameter=v,mae=avg,max=np.max(dif),over=np.mean(np.stack(dif)>.01),
                     steps=u.get('steps',0),check=u.get('check',0.),
                     **{'M'+str(i):n for i,n in zip(LEVELS,np.mean(counts,0))})
            trials.append(rec)
            if avg<best:
                best=avg
                keep=dict(u,method=name)
                chosen=rec
        selected.append(chosen)
        print(name,chosen['parameter'],round(best,8),round(chosen['max'],7),flush=True)
        dump(cost_path(name),keep)
    save('curve_price_dev',trials);save('curve_price_selection',selected)
def price_models():return {k:load(cost_path(k))for k in NAMES+RULES}
if __name__=='__main__':train_prices()
