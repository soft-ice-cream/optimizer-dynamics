"""Matched zero-coupling Fisher test in a finite nuisance mixture.

Averaging over the unknown phase and the signs of every DCT mode is done
analytically. True nuisance draws are used only to generate the observations.
The fitted moments in this diagnostic are exact finite posterior moments,
not learned network outputs or estimates from the nonlinear simulator.
"""
from common import np,sys,save,table,time,ci
from scipy.special import softmax
from scipy.stats import ttest_1samp
from paired_stats import adjust
from ends_geo_dev import DESIGN
from ends_audit_direct import LO,HI,clock_rule
from mixture_limit import thermal_nodes,legendre,spectrum
import ends_geo_slots_moment as matrix

REPS=16
N=64
METHODS=('project1','project2','project3','trunc1','trunc2','trunc3','mean','prior')
PRIMARY=('trunc1_difference','trunc2_difference','mean_difference','second_difference')

def laws(m):
    d,p=thermal_nodes(2)
    sigma,w=legendre(2,LO,HI)
    speed,weight=clock_rule(2)
    rows=np.indices((2,)*6).reshape(6,-1)
    i,j,k,l,t,shared=rows
    S=np.zeros((len(i),4,4));D=np.zeros_like(S)
    S[:,0,0]=S[:,1,1]=sigma[k]**2
    S[:,2,2]=S[:,3,3]=sigma[l]**2
    D[:,0,0]=d[i];D[:,1,1]=d[i]+speed[t]
    D[:,2,2]=d[j];D[:,3,3]=d[j]+speed[t]*m*m
    D[:,1,3]=D[:,3,1]=shared*speed[t]*m
    prior=p[i]*p[j]*w[k]*w[l]*np.exp(weight[t])*.5
    return S,D,prior

def model(i):
    m,K,c=DESIGN[i]
    a,d=spectrum(K);w=c*(a-1./(6.*K*K))
    S,D,p=laws(m)
    C=S[:,None]+w[None,:,None,None]*D[:,None]
    W=np.linalg.inv(C)
    L=np.linalg.cholesky(C)
    logprior=np.log(p)-.5*np.linalg.slogdet(C)[1].sum(1)
    R=2.**(-.5*(m+1))*np.array([[-m,0.],[0.,m],[1.,0.],[0.,1.]])
    return m,K,c,w,d,S,D,p,C,W,L,logprior,R

def projection(S,D,p,w,r):
    n=len(p);J=len(w)
    anchors=w[:4*r:2]
    if r==1:
        a,b=anchors
        M,U=[(p@v.reshape(len(S),-1)).reshape(n,4,4)
             for v in matrix.raw_moments(S,D,a,b)]
        G0,G1=matrix.effective(M,U,a,b)
        return np.linalg.inv(G0[:,None]+w[None,:,None,None]*G1[:,None])
    result=np.empty((n,J,4,4))
    for i in range(n):
        lam,x=matrix.compress(S,D,p[i],anchors)
        result[i]=np.einsum('ja,ij,jb->iab',x,1./(1.+w[:,None]*lam),x,optimize=True)
    return result

def batch(i,u,setup,dev=False):
    m,K,c,w,d,S,D,p,C,W,L,logprior,R=setup
    seed=3009170000+100*i if dev else 3009180000+1000*i+u
    g=np.random.default_rng(seed)
    n=8 if dev else N
    latent=g.choice(len(p),size=n,p=p)
    z=(L[latent]@g.normal(size=(n,K-1,4,1)))
    x=z[:,:,:,0]
    logp=logprior-.5*np.einsum('nji,mjik,njk->nm',x,W,x,optimize=True)
    posterior=softmax(logp,axis=1)
    G=(posterior@W.reshape(len(p),-1)).reshape(n,K-1,4,4)
    y=(G@z)[:,:,:,0]
    def metric(diff):return np.mean(.5*((d[None,:,None]*(diff@R))**2).sum((1,2)))
    info=metric(y)
    vals=dict(i=i,m=m,K=K,c=c,u=u,n=n,seed=seed,information=info)
    for name,q in (('prior',np.broadcast_to(p,(n,len(p)))),('mean',posterior)):
        A=(q@C.reshape(len(p),-1)).reshape(G.shape)
        v=np.linalg.solve(A,z)[:,:,:,0]
        vals[name]=metric(y-v)
    inverse=np.linalg.inv(G)
    for r in (1,2,3):
        Gr=projection(S,D,posterior,w,r)
        delta=G-Gr
        e=(delta@z)[:,:,:,0]
        cols=np.arange(4*r,K-1,2)
        # r=1 keeps j=1 and 3, so the next active zero-based index is 4.
        cut=np.zeros_like(y);cut[:,cols]=y[:,cols]
        vals['project'+str(r)]=metric(e)
        vals['trunc'+str(r)]=metric(cut)
        vals['anchor'+str(r)]=np.max(abs(delta[:,:4*r:2])/(1.+abs(G[:,:4*r:2])))
        if len(cols):
            a=np.einsum('nji,njik,njk->nj',e[:,cols],inverse[:,cols],e[:,cols])
            b=np.einsum('nji,nji->nj',y[:,cols],x[:,cols])
            vals['loewner'+str(r)]=max(0.,np.max(a-b))
        else:vals['loewner'+str(r)]=0.
    for r in (1,2):
        vals[f'trunc{r}_difference']=vals['trunc'+str(r)]-vals['project'+str(r)]
    vals['mean_difference']=vals['mean']-vals['project1']
    vals['second_difference']=vals['project1']-vals['project2']
    assert all(vals['anchor'+str(r)]<1.e-6 and vals['loewner'+str(r)]<1.e-6 for r in (1,2,3)),vals
    assert np.isfinite(list(vals.values())).all()
    return vals

def run():
    rows=[]
    for i in range(len(DESIGN)):
        t0=time.perf_counter()
        setup=model(i)
        for u in range(REPS):rows.append(batch(i,u,setup))
        save('ends_geo_slots_frozen',rows)
        avg=lambda k:np.mean([x[k]for x in rows[-REPS:]])
        print(i,round(time.perf_counter()-t0,2),*['%.3g'%(avg(k)/avg('information'))
            for k in ('mean','trunc1','project1','project2','project3')],flush=True)
    report()

def report():
    rows=table('ends_geo_slots_frozen')
    assert len(rows)==len(DESIGN)*REPS
    estimates=[];tests=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        d=rows[i*REPS:(i+1)*REPS]
        for j,q in enumerate(d):
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']),int(q['u']))==(i,m,K,c,j)
            seed=3009180000+1000*i+j
            assert int(q['seed'])==seed and int(q['n'])==N and seed not in seeds
            seeds.add(seed)
        info=np.mean([float(q['information'])for q in d])
        for key in list(d[0])[7:]:
            v=np.array([float(q[key])for q in d]);a,l,h=ci(v)
            item=dict(i=i,m=m,K=K,c=c,key=key,mean=a,se=v.std(ddof=1)/np.sqrt(len(v)),
                      lo=l,hi=h,max=np.max(v),min=np.min(v),wins=int(np.sum(v>0.)),fraction=a/info)
            estimates.append(item)
            if key in PRIMARY:
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                tests.append(dict(**item,p=p,primary=1,holm=0.))
    assert adjust(tests)==len(PRIMARY)*len(DESIGN)
    for key in PRIMARY:
        z=[q for q in tests if q['key']==key and q['holm']<.05]
        print(key,sum(q['mean']>0 for q in z),sum(q['mean']<0 for q in z))
    save('ends_geo_slots_frozen_estimates',estimates)
    save('ends_geo_slots_frozen_tests',tests)

if __name__=='__main__':{'run':run,'report':report}[sys.argv[1]]()
