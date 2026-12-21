"""Gate-gradient noise, radial stratification, and a small-noise check.
The base logits are fixed before simulating a row. No optimizer is involved.
"""
from gate_residual import *
from scipy.special import gammaincinv
from scipy.integrate import quad_vec
def radial(n,M,s,mode='strat'):
    g=np.random.default_rng(s)
    if mode=='iid':return g.normal(size=(n,M,4))
    m=M//2 if mode=='paired' else M
    assert m>=1 and mode in ('paired','strat','coupled')
    G=g.normal(size=(n,m,4))
    if mode=='coupled':G[:,1::2]=-G[:,::2]
    t=(np.arange(m)+g.random((n,m)))/m
    r2=2.*gammaincinv(2.,t)
    H=G*np.sqrt(r2/inner(G,G))[:,:,None]
    if mode=='paired':H=np.concatenate([H,-H],1)
    return H

def auxiliary(x,M,s,mode):
    Z=radial(len(x['X']),M,s,mode)
    v=scores(Z+x['u'][:,None],x['u'],x['K'])
    return v-v[:,:,1:2]

def analyze(z,t,d,s,n=512,full=False):
    # Many terminal clock and thermal realizations at a fixed visible condition.
    assert len(z)==len(t)==1
    q=bank(np.repeat(z,n,axis=0),np.repeat(t,n,axis=0),d,s,special=True,rounding=STEPS)
    assert abs(q['X']-q['X'][:1]).max()<1.e-8
    a=q['local']
    vals={'iid':a[:,5:]}
    for j,m in enumerate(('strat','paired','coupled')):
        if not full or m=='coupled':vals[m]=auxiliary(q,8,s+2000+j,m)
    out=[]
    for name in ('constant','physical'):
        offset=base(q['X'],name)
        g=softmax(a[:,:5]+offset[:,None],axis=-1)-softmax(offset,axis=-1)[:,None]
        R={k:softmax(v+offset[:,None],axis=-1).mean(1)-softmax(offset,axis=-1)for k,v in vals.items()}
        def vv(w):return np.var(w,axis=0,ddof=1).sum()
        def moment(u,v):return ((u-u.mean(0))*(v-v.mean(0))).sum()/(n-1.)
        raw=g[:,0]
        var=vv(raw)
        v=dict(prior=name,n=n,raw=var,signal=u2(raw),anti=vv(.5*(g[:,0]+g[:,4])),
               sat=np.mean(q['peak']>4.),h=np.expm1(q['X'][0,28]))
        for i,p in enumerate(('slow','full','linear')):
            for key,a0 in R.items():
                cv=g[:,i+1]-a0
                v[p+'_'+key]=vv(raw-cv)
                if full and key=='coupled':
                    v[p+'_coupled_cross']=moment(raw,cv)
                    v[p+'_coupled_cv']=vv(cv)
                if key=='iid':
                    v[p+'_cross']=moment(raw,cv)
                    v[p+'_cv']=vv(cv)
                    v[p+'_mean2']=u2(cv)
        out.append(v)
    return out

def limit(M):
    # Integrate t=R^2/2 ~ Gamma(shape=2, rate=1). The common radial limit
    # uses the prior positive weights at h=u=0, independent of M.
    def score(t):
        a=np.array([-t]*4+[-t/.78-2.*log(.78),-t/4.-2.*log(4.),log(1.5)-4.*np.log1p(.5*t),-t])
        w=softmax(a+np.log(PRIOR))
        return np.r_[w,w@w]*(t*np.exp(-t))
    p=gammaincinv(2.,np.linspace(0.,1.,M+1))
    y=[];err=[]
    for a,b in zip(p[:-1],p[1:]):
        v,e=quad_vec(score,a,b,epsabs=1.e-14,epsrel=1.e-12)
        y.append(v*M);err.append(e)
    z=np.stack(y);m=z.mean(0)
    ref=m[-1]-m[:-1]@m[:-1]
    strat=(z[:,-1]-inner(z[:,:-1],z[:,:-1])).mean()/M
    assert abs(m[:8].sum()-1.)<1.e-9 and strat>0.
    return dict(M=M,var=ref,iid=ref/M,strat=strat,relative=strat/ref,ratio=M*strat/ref,
                M2=M*M*strat,error_est=sum(err))
def run(worker,total):
    t0=time.perf_counter()
    reps=40
    z,t=conditions(reps,4040000000)
    # Typical and weak-noise conditions use disjoint streams.
    for i,k in enumerate(list(GROUPS)+['weak']):
        if i%total!=worker:continue
        rows=[]
        if k!='weak':
            for j in range(reps):
                d=SPEC[k]
                s=4041000000+i*1000000+j*10000
                for v in analyze(z[j:j+1],t[j:j+1],d,s,768):
                    rows.append(dict(group=k,j=j,s=s,heat=d.heat,**v))
        else:
            a=np.array([[.96+.25j,-.3+.87j]])
            b=np.array([[.65,.48]])
            for j in range(7):
                d=Spec(m=3,K=6,tau=.72,nu=0.,heat=1.2/(2**j))
                for l in range(8):
                    s=4041000000+i*1000000+(j*8+l)*10000
                    for v in analyze(a,b,d,s,1024):
                        rows.append(dict(group=k,j=l,s=s,heat=d.heat,**v))
        save('gatevar_'+k,rows)
        print('variance',k,round(time.perf_counter()-t0,1),flush=True)
def report():
    q=[limit(i)for i in (1,2,4,8,16,32,64,128,256,512)]
    assert np.ptp([a['var']for a in q])<1.e-10
    save('gatevar_limit',q)
    for r in q:print('limit',r['M'],r['var'],r['ratio'])
    b=[];p=[]
    for k in list(GROUPS)+['weak']:
        z=table('gatevar_'+k)
        for name in ('constant','physical'):
            for h in sorted(set(float(a['heat'])for a in z)):
                f=[a for a in z if a['prior']==name and float(a['heat'])==h]
                assert len(f)==(8 if k=='weak'else 40)
                g={x:np.mean([float(y[x])for y in f])for x in f[0]if x not in ('group','s','heat','j','prior')}
                v=g['raw']
                u={x:y/v for x,y in g.items() if x not in ('raw','n','signal','h','sat')}
                for m in ('slow','full','linear'):
                    c=u[m+'_cross'];b0=u[m+'_cv']
                    assert abs(1.-2.*c+b0-u[m+'_iid'])<1.e-8
                    u[m+'_opt']=c/b0 if b0 else 0.
                b.append(dict(group=k,prior=name,heat=h,var=v,**u))
                if name=='constant':
                    print(k,h,round(v,7),*[round(u[x],5)for x in ('anti','slow_iid','slow_strat','slow_paired','slow_coupled','full_iid','linear_iid','linear_strat','slow_opt')])
        p.extend(z)
    save('gatevar_means',b);save('gatevar_runs',p)
if __name__=='__main__':
    if len(sys.argv)>1:run(*map(int,sys.argv[1:]))
    else:report()
