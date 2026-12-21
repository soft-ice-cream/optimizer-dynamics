"""Finite-risk comparison with two fixed feature maps and fresh physical data.

The primary estimators integrate independent training-record flips exactly.
Independent sensor replicas and controlled validation are diagnostics only.
They never enter parameters of the deployed two-point student.
"""
from common import np,save,time,sys
from scipy.linalg import cho_factor,cho_solve
from period_core import draws
from gram_engine import simulate_one
from gram_sensor import gaussian
from slowpair import mix,proxy,sphere,AMP
from slowpair_netgrid import digital
from slowpair_head import observation,predict
from gramaudit_orbit import posterior
from gramaudit_sigma_check import statics
from gramaudit_sigma_rb import sensor_energy,reflected_sigma,precision_quantile


MAIN=3180800000
PILOT=3180791000
CASES=tuple((K,m,la)for K in (12,48)for m in (1,3)for la in (.03,1.))
REPS=48
TRAIN=256
TEST=1024
BS=128
FEATS={'channels':np.arange(16,204,17),'network':np.arange(204)}
METHODS=('pair','teacher','k64','a64','iid64','k128')
FULL=dict(thermal=2,clock=3,sensor=5)


def init(seed):
    rng=np.random.default_rng(seed)
    scale=np.sqrt(3./16.)
    return rng.uniform(-scale,scale,(16,16)),rng.uniform(-.25,.25,(1,16))


def student(y,m,la,W):
    p,c=observation(y,m,la)
    hidden=np.tanh(c@W[0]+W[1])
    z=np.column_stack([hidden,np.ones(len(y))])
    f=(p[:,:,None]*z[:,None,:]).reshape(len(y),-1)
    assert f.shape==(len(y),204)
    return f,p.sum(1)


def sample(K,m,la,W,n,seed,plan='study',train=True):
    """Generate one block. A deployment plan computes only its own labels."""
    b=la/np.sqrt(K)
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+1).uniform(-1.,1.,n)
    yp=simulate_one(d,m,t,la/K,False,False)[0]
    yn=simulate_one(d,m,-t,la/K,False,False)[0]
    jp,gp=student(yp,m,la,W)
    jn,gn=student(yn,m,la,W)
    raw=.5*((gp-t/b)[:,None]*jp+(gn+t/b)[:,None]*jn)
    data=dict(f=np.stack([jp,jn],axis=1),g=np.stack([gp,gn],axis=1),
              labels=np.stack([t,-t],axis=1),pair=raw)
    if plan in ('study','teacher'):
        ep=predict(yp,m,la,**FULL)
        en=predict(yn,m,la,**FULL)
        data['teacher_y']=np.column_stack([ep,en])
        data['teacher']=.5*((gp-ep/b)[:,None]*jp+(gn-en/b)[:,None]*jn)
    if plan in ('pair','teacher'):return data
    x,c=statics(d)
    z=gaussian(d,m,la)[2]
    up,un=proxy(x,z,t,m,la)
    rp=student(up,m,la,W)[0]
    rn=student(un,m,la,W)[0]
    obs,w,trend,_,r,R=mix.frame(z,m,la/K,x=x)
    cand=sphere(t,np.random.default_rng(seed+2))
    nodes=np.column_stack([cand,-cand])
    prob=np.full_like(nodes,1./6.)
    s=d[6]
    sensors=[s]
    if plan in ('a64','study'):
        E=sensor_energy(d)
        sensors.append(reflected_sigma(s,E,K))
    if plan=='iid64' or (plan=='study' and train):
        E=sensor_energy(d)
        other=precision_quantile(np.random.default_rng(seed+3).uniform(size=s.shape),E,K)
        sensors.append(other)
        if plan=='study':sensors.append(reflected_sigma(other,E,K))
    bits=[6,7] if plan=='study' and train else [7 if plan=='k128' else 6]
    for j in bits:
        grid=digital(c[:,:2],d[5],c[:,3],j)
        terms=[]
        for sigma in sensors:
            e=mix.evidence(obs,w,trend,R,r,sigma**2,grid)
            mp,mn=posterior(e,t,nodes,prob,AMP*b)
            terms.append(raw-.5*((mp-t)[:,None]*rp+(mn+t)[:,None]*rn)/b)
        data['q'+str(2**j)]=np.stack(terms,axis=1)
    return data


def build(K,m,la,W,seed,train=True,plan='study'):
    n=TRAIN if train else TEST
    start=0 if train else 20
    groups=[sample(K,m,la,W,BS,seed+start+5*j,plan,train)for j in range(n//BS)]
    return {k:np.concatenate([z[k]for z in groups])for k in groups[0]}


def select(data,index):
    return {k:(v if k in ('g','labels','teacher_y')else np.ascontiguousarray(v[...,index]))
            for k,v in data.items()}


def gram(x):
    h=x.reshape(-1,x.shape[-1])
    return (h.T@h)/len(h)


def matrix(f):
    G=gram(f)
    ridge=max(1.e-12,.1*np.trace(G)/len(G))
    return 1.1*G+ridge*np.eye(len(G)),ridge


def rhs(train,method):
    if method in ('pair','teacher'):return train[method]
    if method in ('k64','k128'):return train['q'+method[1:]][:,0]
    if method=='a64':return train['q64'][:,:2].mean(1)
    if method=='iid64':return .5*(train['q64'][:,0]+train['q64'][:,-1 if train['q64'].shape[1]==2 else 2])
    raise KeyError(method)


def separate_fit(train,method,index):
    x=select(train,index)
    A=matrix(x['f'])[0]
    return -cho_solve(cho_factor(A),rhs(x,method).mean(0))


def solve(train,test,b):
    A,kappa=matrix(train['f'])
    R=cho_solve(cho_factor(A),np.eye(len(A)))
    G=gram(test['f'])
    n=len(train['f'])
    H=R@G@R
    def delta(x):
        return b*b*np.sum(x*(x@H))/(n*n)
    def solve0(x):
        return -(R@x.mean(0))
    vec={name:solve0(rhs(train,name))for name in METHODS}
    y=test['labels'].reshape(-1)
    prior=b*test['g'].reshape(-1)
    Z=test['f'].reshape(len(y),-1)
    qraw=test['pair'].mean(0)
    qcv=test['q64'].mean((0,1))
    loss=lambda p:np.mean((p-y)**2)
    raw0=loss(prior)
    full=test['teacher_y'].reshape(-1)
    h=dict(ridge=kappa,raw_prior=raw0,clip_prior=loss(prior.clip(-1.,1.)),
           raw_large=loss(full),clip_large=loss(full.clip(-1.,1.)),
           inv_error=np.max(abs(A@R-np.eye(len(A)))),feature_dim=len(A))
    def risk_cv(v):
        return raw0+b*b*(v@G@v+2.*qcv@v)
    for method,v in vec.items():
        pred=prior+b*(Z@v)
        raw=loss(pred)
        h['raw_'+method]=raw
        h['clip_'+method]=loss(pred.clip(-1.,1.))
        h['cv_'+method]=risk_cv(v)
        h['out_'+method]=np.mean(abs(pred)>1.)
        assert abs(raw-raw0-b*b*(v@G@v+2.*qraw@v))<3.e-10*(1.+abs(raw))
        assert np.max(abs(A@v+rhs(train,method).mean(0)))<1.e-8
    for k in ('64','128'):
        q=train['q'+k]
        assert q.shape[1]==4
        mid=.5*(q[:,::2]+q[:,1::2])
        diff=.5*(q[:,::2]-q[:,1::2])
        gain=.5*sum(delta(diff[:,j])for j in range(2))
        gap=.5*delta(mid[:,0]-mid[:,1])
        assert gain>=0. and gap>=0.
        mean=.5*sum(risk_cv(solve0(mid[:,j]))for j in range(2))
        h['gain'+k]=gain
        h['gap'+k]=gap
        h['anti'+k]=mean
        h['known'+k]=mean+gain
        h['full'+k]=mean-gap
        h['iid'+k]=mean+.5*(gain-gap)
        if k=='64':
            h['fit_error']=np.max(abs(solve0(mid[:,0])-vec['a64']))
            h['indiv_gain']=delta(diff[:,0])
    h['primary128']=h['anti128']-h['anti64']+h['gain128']
    h['primaryiid']=.5*(h['gain64']-h['gap64'])
    return h


def design(i,rep,pilot=False):
    K,m,la=CASES[i]
    seed=PILOT+i*500+rep*120 if pilot else MAIN+i*6000+rep*120
    W=init(seed+100)
    train=build(K,m,la,W,seed)
    test=build(K,m,la,W,seed,False)
    rows=[]
    for name,index in FEATS.items():
        row=dict(i=i,rep=rep,seed=seed,K=K,m=m,la=la,feature=name,n=TRAIN,test=TEST)
        row.update(solve(select(train,index),select(test,index),la/np.sqrt(K)))
        assert all(np.isfinite(v)for k,v in row.items()if k!='feature')
        rows.append(row)
    return rows


def check():
    rows=[]
    enums=[]
    for i in (0,3,5,6):
        K,m,la=CASES[i]
        seed=PILOT+5000+200*i
        W=init(seed+100)
        train=build(K,m,la,W,seed)
        for method in METHODS:
            independent=build(K,m,la,W,seed,True,method)
            for feat,index in FEATS.items():
                err=np.max(abs(separate_fit(independent,method,index)-separate_fit(train,method,index)))
                assert err<1.e-10,err
                rows.append(dict(i=i,seed=seed,feature=feat,method=method,error=err))
        # Exact check by enumerating all independent training-record flips
        # for a six-pair subset, compared against synchronized flips.
        test=build(K,m,la,W,seed,False)
        for feat,index in FEATS.items():
            d=select({k:v[:6]for k,v in train.items()},index)
            t=select(test,index)
            out=solve(d,t,la/np.sqrt(K))
            R=np.linalg.inv(matrix(d['f'])[0])
            G=gram(t['f'])
            q=d['q64']
            a=separate_fit({k:v[:6]for k,v in train.items()},'a64',index)
            C=[]
            for j in range(64):
                u=(j>>np.arange(6))%2
                v=-R@q[np.arange(6),u].mean(0)
                C.append((v-a)@G@(v-a)*la**2/K)
            assert abs(np.mean(C)-out['indiv_gain'])<2.e-11*(1.+np.mean(C))
            print('enumeration',i,feat,np.mean(C),out['indiv_gain'],.5*(C[0]+C[-1]),flush=True)
            enums.append(dict(i=i,seed=seed,feature=feat,total=64,
                              exact=np.mean(C),diagonal=out['indiv_gain'],
                              synced=.5*(C[0]+C[-1]),
                              error=abs(np.mean(C)-out['indiv_gain'])))
    save('gramaudit_sigma_fit_check',rows)
    save('gramaudit_sigma_fit_enum',enums)


def main(worker):
    rows=[]
    pilot=worker=='pilot'
    t0=time.perf_counter()
    for i in range(len(CASES)):
        if pilot and i not in (0,3,6,7):continue
        if not pilot and i%2!=int(worker):continue
        for r in range(1 if pilot else REPS):
            rows+=design(i,r,pilot)
            if (r+1)%8==0 or pilot:
                save('gramaudit_sigma_fit_'+worker,rows)
                print(i,r,round(time.perf_counter()-t0,2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:main(sys.argv[1])
