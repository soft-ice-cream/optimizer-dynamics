"""Post-protocol stress comparison with a conservative linear correction.
Penalty is selected on a training-only validation quarter. Zero correction
is always an option. The mixed work likelihood is the common reference.
"""
from crossdyn_fit import *
from crossdyn_base import leg,grid,reference
from paired_stats import adjust
from scipy.special import softmax,logsumexp
from scipy.stats import ttest_1samp,binomtest

PENALTY=np.r_[np.inf,10.**np.arange(2.,-4.1,-.5)]
OPTIONS=(('mle',N),('mle4',LARGE),('latent',N),('joint',N))
def design(train,x):
    mu=train.mean(0);sd=np.maximum(train.std(0),1.e-4)
    return np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-5.,5.)])
def moments(base):
    P=leg(grid(base.shape[1])[0])
    weight=softmax(base.astype(float),axis=1)
    m=weight@P
    E=weight@(P[:,:,None]*P[:,None,:]).reshape(len(P),4)
    return m,E.reshape(-1,2,2)-m[:,:,None]*m[:,None,:]
def solve(x,t,m,q,ridge):
    # Quadratic expansion of conditional log-partition at the uncorrected grid.
    n,p=x.shape
    h=np.empty((p,2,p,2))
    for i in range(2):
        for j in range(2):h[:,i,:,j]=x.T@(x*q[:,i,j,None])/n
    g=(x.T@(t-m)/n).reshape(-1)
    H=h.reshape(2*p,2*p)
    out=[]
    for r in ridge:
        w=np.zeros((p,2)) if not np.isfinite(r) else np.linalg.solve(H+r*np.eye(2*p),g).reshape(p,2)
        out.append(w)
    return out

def improvement(base,c,t):
    P=leg(grid(base.shape[1])[0])
    return np.sum(c*t,axis=1)-logsumexp(base+c@P.T,axis=1)

def trial(data,testx,key,n):
    d=select(data,n)
    if key=='joint':t=ca.target(d,'joint/int')
    elif key=='latent':t=ca.target(d,'latent')
    else:t=leg(d['theta']/AMP)
    x=d['features']
    base=d['base'].astype(float)
    base-=logsumexp(base,axis=1,keepdims=True)
    m,q=moments(base)
    n0=3*n//4
    inner=design(x[:n0],x)
    weights=solve(inner[:n0],t[:n0],m[:n0],q[:n0],PENALTY)
    def output(z,w):return 2.*np.tanh((z@w)/2.)
    scores=np.array([improvement(base[n0:],output(inner[n0:],w),t[n0:]).mean()for w in weights])
    index=np.argmax(scores)
    reg=PENALTY[index]
    w=solve(design(x,x),t,m,q,[reg])[0]
    return output(design(x,testx),w),int(index),scores[index]

def run():
    rows=[]
    for law,u in cases(False):
        d=load(path(CACHE,law,u))
        ev=d['test']
        est=load(path(OUTPUTS,law,u))
        stat=est['stats'][:,0]
        grid_key=names(law).index('grid')
        direct=stat[grid_key]
        main=stat[names(law).index(MAIN)]
        testx=ca.working(ev['obs'],law)
        value=reference(ev['obs'],law)
        truth=leg(ev['theta']/AMP)
        # Validate our independent log-likelihood correction against the stored model.
        network=predict(testx,restore(law,u)[MAIN])
        err=abs(main-direct-improvement(value,network,truth).mean())
        if err>1.e-9:raise ArithmeticError('Score mismatch')
        for key,n in OPTIONS:
            coeff,j,tune=trial(d['train'],testx,key,n)
            score=direct+improvement(value,coeff,truth).mean()
            rows.append(dict(law=law,u=u,key=key,n=n,index=j,reg='zero' if j==0 else PENALTY[j],
                             valid_gain=tune,gain=score,delta=main-score,ref=direct,primary_gain=main,err=err))
        print(law,u,flush=True)
    save('crossdyn_ridge',rows)
    summary=[]
    for law in LAW:
        for key,n in OPTIONS:
            r=[v for v in rows if v['key']==key and v['law']==law]
            delta=np.array([v['delta']for v in r])
            m,lo,hi=ci(delta)
            p=ttest_1samp(delta,0.).pvalue
            wins=int((delta>0.).sum());losses=int((delta<0.).sum())
            sign=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
            summary.append(dict(law=law,key=key,n=n,gain=np.mean([v['gain']for v in r]),
                       mean=m,low=lo,high=hi,zero=sum(v['index']==0 for v in r),
                       positive=wins,negative=losses,p=p,sign=sign,primary=1,holm=''))
    assert adjust(summary)==12
    save('crossdyn_ridge_summary',summary)
    for r in summary:print(r['law'],r['key'],r['mean'],r['holm'],r['zero'])
if __name__=='__main__':run()
