"""Finite dual-gain experiment. Every method learns the same fixed readout.

Each group is independently retrained, with paired test and independent
training simulations, common weights, and a fixed unobserved nuisance grid.
No hidden simulation state or reference teacher enters deployed features.
"""
from common import np,save,time,table,sys,ROOT
from scipy.linalg import cho_factor,cho_solve
from scipy.special import softmax
from period_core import draws
from gram_sensor import gaussian
from duo_physics import labels
from gainlocal import equation
from gainlocal_integral import posterior
from gramaudit_sigma_check import statics
from gramaudit_vector import (chart,proxy,evidence,centered,hermite,continuous,
                              rule,AMP,mix,integrate,angles)
from gramaudit_sigma_results import describe,holm
from slowpair_netgrid import digital

CASES=tuple((K,m,la) for K in (12,48) for m in (1,2,3) for la in (.03,1.,8.64))
CHARTS=('triangle','rotate','tensor9','tensor16','frame6')
LABELS=('binary','H1','H3')+CHARTS+('dense',)
METHODS=('raw','teacher')+LABELS
REF=('prior','strong')
LIB=dict(thermal=2,sensor=2,clock=3,prior=6,phase_passes=2,dephase=1.)
TRAIN=256
SMALL=64
TEST=512
REPS=32
BITS=5
ORDER=22
WIDTH=12
FEATURES={'channels':np.array([0,1+WIDTH]),'network':np.arange(2*(1+WIDTH))}
MAIN=3187810000
PILOT=3187805200


def init(seed):
    rng=np.random.default_rng(seed)
    s=np.sqrt(3./14.)
    return rng.uniform(-s,s,(14,WIDTH)),rng.uniform(-.25,.25,(1,WIDTH))


def student(y,m,la,W,nodes=ORDER):
    """Frozen, observation-only slow mixture with a small latent grid."""
    b=la/np.sqrt(y.shape[1])
    x=mix.position(y)
    S=mix.sensor(y)
    grid,lw=mix.grid(thermal=1,clock=2)
    z=evidence(y,m,la,x,S,grid,lw)
    scale=np.array([1.,AMP*b,AMP*b]+[(AMP*b)**2]*3)
    mean=integrate(z*scale,*rule(nodes))
    g=mean/b
    weights=softmax(z[:,:,0],axis=1)
    diag=np.einsum('nm,nmi->ni',weights,z[:,:,[3,5]])
    cross=np.sum(weights*z[:,:,4],axis=1)
    unit=x/np.maximum(.2,abs(x))
    phase=(unit[:,1]*unit[:,0].conj()**m)**2
    r=np.sqrt(.01+la)
    c=np.column_stack([(abs(x)-1.)/.4,phase.real,phase.imag,.58*np.log(S/.07**2),
                       weights@grid[:,2]-1.4,2.*(weights@grid[:,3]) -1.,
                       np.log1p(diag)-np.log1p(1./(.01+la)),
                       cross/np.sqrt((1.+diag).prod(1)),np.arcsinh((r*g)**2),
                       np.arcsinh(r*r*g.prod(1))])
    layer=np.column_stack([np.ones(len(y)),np.tanh(c@W[0]+W[1])])
    f=(g[:,:,None]*layer[:,None,:]).reshape(len(y),-1)
    return mean,f


def training(d,t,m,la,W):
    K=d[7].shape[1]
    y=np.stack([labels(d,m,s*(AMP*t),la/K,fast=True)[0]for s in (1.,-1.)],axis=1)
    flat=y.reshape(-1,K,2)
    g,f=student(flat,m,la,W)
    return y,g.reshape(-1,2,2),f.reshape(len(t),2,-1)


def nuisance(d,t,m,la,W,bits=BITS):
    K=d[7].shape[1]
    n=len(t)
    x,c=statics(d)
    z=gaussian(d,m,la)[2]
    Y=proxy(x,z,t,m,la)
    f=student(Y.reshape(2*n,K,2),m,la,W)[1].reshape(n,2,-1)
    grid=digital(c[:,:2],d[5],c[:,3],bits)
    e=evidence(z,m,la,x,d[6]**2,grid)
    return f,e


def outer(f,u):
    return .5*np.einsum('nji,njk->nik',f,u)


def work(case,W,n,seed,train,verify=False):
    K,m,la=case
    b=la/np.sqrt(K)
    d=draws(n,K,m,seed)
    t=np.random.default_rng(seed+1).uniform(-1.,1.,(n,2))
    y,g,f=training(d,t,m,la,W)
    flat=y.reshape(-1,K,2)
    target=t[:,None,:]*np.array([1.,-1.])[None,:,None]
    strong=equation(flat,m,la/K,**LIB)
    high=posterior(strong)[:,4:6].reshape(n,2,2)
    raw=outer(f,(g-target)/b)
    data=dict(target=target,g=g,f=f,raw=raw,strong=high,teacher=outer(f,(g-high)/b))
    F,e=nuisance(d,t,m,la,W)
    p=angles(d)
    controlled=lambda q:raw-outer(F,q-target/b)
    labels0={k:centered(e,t,*chart(t,k,phase=p),b)for k in (CHARTS if train else ('tensor16',))}
    diag={}
    if train:
        labels0['binary'],labels0['H1'],labels0['H3']=hermite(e,t,b)
        labels0['dense']=continuous(e,t,b,ORDER)
        for name in LABELS:
            q=labels0[name]
            diag['error_'+name]=np.mean((q-labels0['dense'])**2)
            diag['outside_'+name]=np.mean(abs(q*b)>1.+1.e-12)
            diag['max_'+name]=np.max(abs(q*b))
    for k,q in labels0.items():data[k]=controlled(q)
    if verify:
        g1,f1=student(flat*np.array([1.,-1.]),m,la,W)
        gg=g.reshape(-1,2)
        ff=f.reshape(2*n,-1)
        strong2=posterior(strong,n=42,refine=2.)[:,4:6].reshape(n,2,2)
        dense2=continuous(e,t,b,38)
        dense3=continuous(e,t,b,56)
        alt=student(flat,m,la,W,nodes=40)[0]
        diag.update(parity=np.max(abs(g1+gg)),features=np.max(abs(f1+ff)),
                    student=np.max(abs(alt-gg)),strong=np.max(abs(strong2-high)),
                    dense=np.max(abs(labels0['dense']-dense2)),
                    dense2=np.max(abs(dense2-dense3)))
    return data,diag


def train_test(i,j,pilot=False):
    seed=PILOT+i*80 if pilot else MAIN+3200*i+95*j
    case=CASES[i]
    W=init(seed+70)
    train,diag=work(case,W,TRAIN,seed,True)
    test,_=work(case,W,TEST,seed+10,False)
    return seed,train,test,diag


def gram(f):
    z=f.reshape(-1,f.shape[-1])
    return (z.T@z)/len(z)


def solver(M):
    ridge=.1*max(1.e-8,np.trace(M)/len(M))
    R=1.1*M+ridge*np.eye(len(M))
    return R,cho_factor(R),ridge


def solve(train,test,b,N,ix):
    M=gram(train['f'][:N,:,ix])
    f=test['f'][:,:,ix]
    G=gram(f)
    R,C,ridge=solver(M)
    loss=lambda x:np.mean((x-test['target'])**2)
    prior=loss(test['g'])
    row=dict(ridge=ridge,raw_prior=prior,raw_strong=loss(test['strong']),
             cv_prior=prior,clip_prior=loss(test['g'].clip(-1.,1.)),
             clip_strong=loss(test['strong'].clip(-1.,1.)))
    cv=test['tensor16'][:,ix,:].mean(0)
    raw=test['raw'][:,ix,:].mean(0)
    q=lambda A,B:np.sum(A*B)
    fit=direct=0.
    for name in METHODS:
        L=train[name][:N,ix,:]
        rhs=L.mean(0)
        V=-cho_solve(C,rhs)
        fit=max(fit,np.max(abs(R@V+rhs))/(1.+np.max(abs(rhs))))
        u=prior+.5*b*b*q(V,G@V)
        pred=test['g']+b*(f@V)
        direct=max(direct,abs(u+b*b*q(V,raw)-loss(pred)))
        row['var_'+name]=np.var(L,axis=0,ddof=1).sum()
        row['cv_'+name]=u+b*b*q(V,cv)
        row['raw_'+name]=loss(pred)
        row['clip_'+name]=loss(pred.clip(-1.,1.))
        row['tail_'+name]=np.mean(abs(pred)>1.)
    row['fit_diff']=fit
    row['direct_diff']=direct
    assert fit<1.e-9 and direct<1.e-9 and all(np.isfinite(v)for v in row.values())
    return row


def trial(i,j,pilot=False):
    seed,train,test,diag=train_test(i,j,pilot)
    K,m,la=CASES[i]
    result=[]
    for name,ix in FEATURES.items():
        for n in (SMALL,TRAIN):
            stats=solve(train,test,la/np.sqrt(K),n,ix)
            result.append(dict(i=i,rep=j,K=K,m=m,la=la,feature=name,n=n,test=TEST,
                               seed=seed,**diag,**stats))
    return result


def run(worker):
    pilot=worker=='pilot'
    path='gramaudit_vector_fit_'+worker
    rows=table(path) if not pilot and (ROOT/(path+'.csv')).exists() else []
    complete={(int(r['i']),int(r['rep']))for r in rows}
    assert len(complete)*4==len(rows)
    tic=time.perf_counter()
    for i in range(len(CASES)):
        if pilot and i not in (0,5,8,10,13,17):continue
        for j in range(1 if pilot else REPS):
            if not pilot and j%2!=int(worker):continue
            if (i,j) in complete:continue
            rows+=trial(i,j,pilot)
            if pilot or j%8>=6:
                save(path,rows)
                print(worker,i,j,round(time.perf_counter()-tic,2),flush=True)


def check():
    rows=[]
    for i,(K,m,la) in enumerate(CASES):
        key=PILOT+80*i+20
        W=init(key+2)
        n=48
        _,diag=work(CASES[i],W,n,key,True,True)
        rows.append(dict(i=i,K=K,m=m,la=la,n=n,seed=key,**diag))
        print(i,*(round(diag[k],11)for k in ('parity','features','student','strong','dense','dense2')),flush=True)
    save('gramaudit_vector_fit_check',rows)


if __name__=='__main__':
    if sys.argv[1]=='check':check()
    elif sys.argv[1]=='summary':
        from gramaudit_vector_results import summary
        summary()
    else:run(sys.argv[1])
