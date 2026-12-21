"""Common estimator. Loss, prediction and normalization require no simulation at test time."""
from common import *
import ends_features as features
from posterior_gate import AMP
from period_store import load,dump
from scipy.special import expit
from scipy.stats import rankdata
def roc_auc_score(target,vals):
    ok=np.asarray(target)==1.
    n=ok.sum()
    return (rankdata(vals)[ok].sum()-.5*n*(n+1))/(n*(len(ok)-n))
def subset(x,r):return {k:v[r]for k,v in x.items()}
def stack(x,a):return {k:np.concatenate([x[k],a[k]],axis=0)for k in x}
def unique(x,a,mask):return {k:np.where(mask[:,None]if v.ndim==2 else mask,v,a[k])for k,v in x.items()}
def supervision(tr,method,n):
    pre=method.split('_')[0]
    if method in tr['L']:
        assert 1<=n<=len(tr['M'])
        return subset(tr['x'],slice(n)),tr['M'][:n],tr['L'][method][:n]*AMP
    if pre in ('hard','rb','sensorRB','crn'):
        assert 1<=n<=len(tr['z'])
        paired=pre=='crn'
        p,a=[subset(tr[k],slice(n))for k in ('p','a')]
        mask=tr['z'][:n]>0.
        x=stack(p,a)if paired else unique(p,a,mask)
        h=method.split('_')[-1]
        if h in ('hard','crn'):u,v=np.ones(n),-np.ones(n)
        elif h=='rb':u,v=tr['hp'][:n],tr['hn'][:n]
        elif h=='sensorRB':u,v=tr['sp'][:n],tr['sn'][:n]
        else:raise KeyError(h)
        z=np.r_[u,v]if paired else np.where(mask,u,v)
        return x,np.ones_like(z),z
    raise KeyError(method)
def plan(x,b,skip=True):
    c=features.norm(x)
    c.update(b=b,skip=float(skip),weight=float(AMP*b*c['scale']))
    return c
def design(x,c,aug=0):
    a,e=features.transform(x,c)
    g=c['skip']*x['mixed']/c['scale']
    if aug==1:a=np.column_stack([a,e*(x['mixed']/c['scale'])[:,None]])
    if aug==2:a=a[:,:10]
    return a,e,g
def log2cosh(v):return np.logaddexp(v,-v)
def fit(x,M,T,b,ridge=.1,skip=True,aug=0,steps=12,quadratic=False):
    c=plan(x,b,skip);c.update(aug=aug)
    a,e,g=design(x,c,aug)
    p=a.shape[1]
    n=len(M);w=c['weight']
    # solve the convex penalized objective in g=f/(A b scale) units
    d=T/w
    if ridge<1.e-9:raise ValueError('need a strictly positive penalty')
    I=np.eye(p)*ridge
    def objective(q):
        t=g+a@q
        return (M*(log2cosh(w*t)-np.log(2.))/w**2-d*t).mean()+.5*ridge*(q@q)
    q=np.zeros(p)
    if quadratic:
        q=np.linalg.solve(a.T@(a*M[:,None])/n+I,a.T@(d-M*g)/n)
    else:
        for it in range(steps):
            t=g+a@q
            v=np.tanh(w*t)
            grad=a.T@(M*v/w-d)/n+ridge*q
            if abs(grad).max()<1.e-10:break
            H=a.T@(a*(M*(1.-v*v))[:,None])/n+I
            u=np.linalg.solve(H,grad)
            base=objective(q)
            rate=1.
            while rate>1.e-5 and objective(q-rate*u)>base-1.e-4*rate*grad@u+1.e-14:
                rate*=.5
            q-=rate*u
    c.update(coeff=q,quadratic=int(quadratic))
    return c
def predict(x,c):
    a,e,g=design(x,c,int(c.get('aug',0)))
    if 'coeff'in c:
        f=(g+a@c['coeff'])*c['weight']
        if c['quadratic']:return np.arctanh(np.clip(f,-.98,.98))
        return f
    gate=e@c['wi']+c['bi']
    gate=gate*expit(gate)
    if 'wh'in c:
        gate=gate@c['wh']+c['bh']
        gate=gate*expit(gate)
    out=gate@c['wo']+c['bo']
    return (g+np.sum(out*a,1))*c['weight']
def score(xp,xa,test,norm=1.,auc=False):
    # Paired derivatives and the sensor contrast are evaluations, not input to prediction.
    c=.5*(log2cosh(xp)+log2cosh(xa))-np.log(2.)
    signed=.5*(xp-xa)
    cond=.5*(xp*test['sp']+xa*test['sn'])
    p=np.tanh(xp);a=np.tanh(xa)
    B=.5*(p*p+a*a)
    base=dict(gain=np.mean(signed-c)/norm,check=np.mean(cond-c)/norm,
        brier=np.mean(p-a-B)/norm,check_brier=np.mean(p*test['sp']+a*test['sn']-B)/norm,
        accuracy=.5+.25*(np.sign(xp)-np.sign(xa)).mean(),
        obs_sd=np.sqrt(np.mean(.5*(xp*xp+xa*xa))/norm),maxabs=max(abs(xp).max(),abs(xa).max()))
    if auc:
        n=len(xp)
        if n!=len(xa) or n<2:raise ValueError('Paired AUROC requires matching records')
        all_pairs=roc_auc_score(np.repeat([1.,0.],n),np.r_[xp,xa])
        base['auc']=(all_pairs*n*n-(xp>xa).sum()-.5*(xp==xa).sum())/(n*(n-1))
    return base
def dev():
    from ends_data import DEVELOPMENT,trial
    rows=[]
    for i,(K,m,la)in enumerate(DEVELOPMENT):
        b=la/np.sqrt(K);norm=(AMP*b)**2
        test=load(trial(i,4))
        xp=test['p'];xa=test['a']
        def record(k,j,r,p,a,aug=0):
            row=score(p,a,test,norm)
            rows.append(dict(i=i,j=j,key=k,r=r,K=K,m=m,la=la,aug=aug,**row))
        for k in ('linear','mixed'):record(k,-1,-1,xp[k]*AMP*b,xa[k]*AMP*b)
        record('external',-1,-1,test['mixp'],test['mixa'])
        for u in range(4):
            tr=load(trial(i,u))
            for k in [*list(tr['L']),'hard','rb','sensorRB','crn','crn_rb','crn_sensorRB']:
                x,M,T=supervision(tr,k,2048)
                for r in (.005,.05,.5,2.):
                    for aug in ((0,1)if k in ('crn','origin','full','sensor','rb','crn_rb')else(0,)):
                        c=fit(x,M,T,b,r,aug=aug)
                        p,a=predict(xp,c),predict(xa,c)
                        record(k,u,r,p,a,aug)
        print(i,round(np.mean(test['sp']**2)/norm,4),flush=True)
    save('ends_dev',rows)
if __name__=='__main__':dev()
