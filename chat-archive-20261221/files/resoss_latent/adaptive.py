"""Adaptive number and choice of resonance phases. Independent randomized design blocks."""
from features import *
from system6 import step,soft
from summaries import holm,interval
from scipy.stats import t,binomtest
BLOCKS=24
SYSTEMS=('none','single','double','unequal')
METHODS=('free','support','select','balance')
def design(r,case):
    rng=np.random.default_rng(5310000000+10000*r)
    K=int(rng.integers(9,24))
    a=rng.uniform(.32,.62);T=rng.uniform(.15,.36);gamma=rng.uniform(.09,.18)
    delta=rng.uniform(-1.4,1.4,6);delta[0]=0.
    om=np.array([1.,2.18,1.31,1.52,1.77,2.35])+rng.uniform(-.04,.04,6)
    om[0]=1.
    if case!='none':om[1]=2.
    if case=='double':om[5]=2.
    h=TAU/(K*32)
    freq=2*np.pi*om/32+delta*h
    g=np.exp(-2.*gamma*h)
    return K*32,(np.cos(freq),np.sin(freq),a*h,g,np.sqrt(T*(1.-g*g))),dict(K=K,a=a,T=T,gamma=gamma,
         **{f'b{k}':q for k,q in enumerate(om)},**{f'd{k}':q for k,q in enumerate(delta)})
@njit
def stress_step(z,noise,c,s,amp,g,b,scale):
    # Same sign convention as system6. Only the source kick is scaled.
    out=np.empty_like(z)
    peak=np.zeros(len(z))
    for i in range(len(z)):
        w=z[i].copy()
        for l in range(noise.shape[1]):
            x,dx=soft(np.sqrt(2.)*w[0].real)
            v=0.
            for j in range(6):
                q=np.sqrt(2.)*w[j].real
                peak[i]=max(peak[i],abs(q))
                if j:
                    val,d=soft(q);v+=val
                    w[j]=complex(c[j],s[j])*complex(w[j].real,g*(w[j].imag+amp*x*x*d/np.sqrt(2.))-b*noise[i,l,j]/np.sqrt(2.))
            w[0]=complex(c[0],s[0])*complex(w[0].real,g*(w[0].imag+scale*amp*np.sqrt(2.)*x*dx*v)-b*noise[i,l,0]/np.sqrt(2.))
        out[i]=w
    return out,peak
def gen(r,case):
    count,args,tag=design(r,case)
    s=5410000000+100000*r+10000*SYSTEMS.index(case)
    g=np.random.default_rng(s)
    z=start(2048,g)
    states=[z];peak=np.zeros(2048)
    for t in range(4):
        y=np.empty_like(z)
        for i in range(0,2048,128):
            noise=g.standard_normal((128,count,6))
            if case=='unequal':a,b=stress_step(z[i:i+128],noise,*args,.2)
            else:a,b=step(z[i:i+128],noise,*args)
            if i==0 and t==0:
                u,v=stress_step(z[:5],noise[:5],*args,1.)
                q,p=step(z[:5],noise[:5],*args)
                assert abs(u-q).max()<1.e-9 and abs(v-p).max()<1.e-9
            y[i:i+128]=a
            peak[i:i+128]=np.maximum(b,peak[i:i+128])
        z=y
        if t!=2:states.append(z)
    perm=np.random.default_rng(s+1).permutation(6)
    return np.array(states)[:,:,perm],perm,dict(r=r,case=case,seed=s,peak=peak.max(),sat=(peak>4.).mean(),**tag)
def model(a,h,y,tst,lam=1.e-6):
    # Inputs a,h include fitting and held-out covariates, y contains fitting targets only.
    # Columns are residualized against the six current actions.
    train=~tst
    assert train.sum()==len(y)
    f=np.column_stack((np.ones(len(a)),a))
    X=f[train];inv=np.linalg.pinv(X)
    base=f@(inv@y)
    u=h.reshape(len(h),-1)
    z=(u-f@(inv@u[train])).reshape(h.shape)
    b=z[train];v=z[tst]
    residual=y-base[train]
    g=np.einsum('nki,nkj->kij',b,b)
    cov=np.einsum('nki,nj->kij',b,residual)
    fit=np.linalg.solve(g+lam*len(y)*np.eye(2),cov)
    scores=(fit*cov).sum(1)
    ind=np.arange(30)
    both=scores[ind,I]+scores[ind,J]
    fixed=(np.einsum('kij,kj->ki',fit,FLOW)*np.einsum('kij,kj->ki',cov,FLOW)).sum(1)
    order={k:np.argsort(-q)[:2]for k,q in [('free',scores.sum(1)),('support',both),('balance',fixed)]}
    order['select']=order['balance']
    result={}
    for k in METHODS:
        trials=[base[tst]]
        for size in [1,2]:
            idx=order[k][:size]
            B=b[:,idx].reshape(len(y),-1)
            V=v[:,idx].reshape(tst.sum(),-1)
            C=B.T@B+lam*len(y)*np.eye(2*size)
            D=B.T@residual
            if k=='balance':
                shapes=np.repeat(FLOW[idx],2,axis=0)
                coef=np.linalg.solve(C*(shapes@shapes.T),(D*shapes).sum(1))
                out=V@(coef[:,None]*shapes)
            elif k=='support':
                beta=np.zeros_like(D)
                for j in np.unique([I[idx],J[idx]]):
                    ix=np.flatnonzero(np.repeat((I[idx]==j)|(J[idx]==j),2))
                    beta[ix,j]=np.linalg.solve(C[np.ix_(ix,ix)],D[ix,j])
                out=V@beta
            else:out=V@np.linalg.solve(C,D)
            trials.append(base[tst]+out)
        result[k]=np.stack(trials,0)
    return result,order
def evalset(u,b,y,n):
    a=energy(b)
    h=pairs(b)
    cost={k:np.zeros(3)for k in METHODS}
    for f in range(4):
        tst=np.arange(n)%4==f
        preds,_=model(a[:n],h[:n],y[:n][~tst],tst)
        for k in METHODS:cost[k]+=np.mean((preds[k]-y[:n][tst])**2,axis=(1,2))
    pred,order=model(a,h,y[:n],np.arange(len(b))>=n)
    ids={k:int(np.argmin(cost[k]))for k in METHODS}
    results={k:pred[k][ids[k]] for k in METHODS}
    results.update(actions=pred['balance'][0],forced=pred['balance'][2],
                   history=predict(np.c_[a,a-energy(u)],y,n),
                   full=predict(np.c_[a,h.reshape(len(b),-1)],y,n))
    results['own']=np.column_stack([predict(a[:,j:j+1],y[:,j:j+1],n)[:,0]for j in range(6)])
    assert all(np.isfinite(p).all()for p in results.values())
    return results,ids,order
def run(w,njobs):
    t=time.perf_counter()
    rows=[];plans=[]
    for r in range(w,BLOCKS,njobs):
        for c in SYSTEMS:
            z,perm,plan=gen(r,c);plans.append(plan)
            for n in (64,256,1024):
                for lag in (1,3):
                    u,b,y=dataset(z,n,lag)
                    pred,levels,order=evalset(u,b,y,n)
                    for name,p in pred.items():
                        keep=levels.get(name,2 if name=='forced'else -1)
                        tag=order[name if name!='forced'else 'balance'][:keep]if keep>0 else []
                        got={f'{perm[I[i]]}-{perm[J[i]]}'for i in tag}
                        ref=set()if c=='none'else {'0-1','0-5'}if c=='double'else {'0-1'}
                        rows.append(dict(case=c,r=r,n=n,lag=lag,name=name,mse=np.mean((p-y[n:])**2),
                                         kept=keep,chosen=' '.join(sorted(got)),hit=int(got==ref)if keep>=0 else -1))
        print(r,round(time.perf_counter()-t,1),flush=True)
    put('adapt_part'+str(w),rows);put('design_part'+str(w),plans)
def aggregate():
    from summaries import load_parts
    data=load_parts('adapt',4)
    d={(v['case'],int(v['r']),int(v['n']),int(v['lag']),v['name']):v for v in data}
    names=list(dict.fromkeys(v['name']for v in data))
    assert len(d)==len(data)==BLOCKS*4*6*9
    primary=[];means=[];groups=[]
    cases={'pooled':SYSTEMS[:3],**{k:[k]for k in SYSTEMS}}
    for group,g in cases.items():
        for n in (64,256,1024):
            for h in (1,3):
                tag=dict(group=group,n=n,lag=h)
                def vec(name,k='mse'):
                    return np.array([[float(d[c,r,n,h,name][k])for r in range(BLOCKS)]for c in g]).mean(0)
                for name in names:
                    means.append(dict(**tag,name=name,mse=vec(name).mean(),kept=vec(name,'kept').mean(),exact=vec(name,'hit').mean()))
                comp=[('balance',v)for v in ('free','support','select','actions','history','full','forced')]+[('select','free')]
                if group!='pooled':comp.append(('balance','own'))
                for a,b in comp:
                    x=vec(a);y=vec(b)
                    z=y-x;w=(z>0).sum();l=(z<0).sum()
                    m,lo,hi=interval(z)
                    sd=z.std(ddof=1)/np.sqrt(BLOCKS)
                    pt=2*t.sf(abs(m)/sd,BLOCKS-1)if sd else float(m==0)
                    ps=binomtest(int(w),int(w+l)).pvalue if w+l else 1.
                    entry=dict(**tag,method=a,compare=b,first=x.mean(),other=y.mean(),gain=m,low=lo,high=hi,wins=w,loss=l,p=pt,sign=ps)
                    (primary if group=='pooled'else groups).append(entry)
    assert len(primary)==48
    for name,v in [('main',primary),('groups',groups)]:
        print(name,holm(v));put('adapt_'+name,v)
    put('adapt_means',means)
    for a in primary:print(a['n'],a['lag'],a['method'],a['compare'],round((1-a['first']/a['other'])*100,3),a['pass_both'])
if __name__=='__main__':
    if sys.argv[1]=='report':aggregate()
    else:run(*map(int,sys.argv[1:]))
