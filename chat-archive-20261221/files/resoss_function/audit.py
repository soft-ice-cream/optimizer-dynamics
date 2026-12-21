"""Alternate CPU checks, including sample-wise output derivatives and phase bound."""
from spectrum import *
from scipy.stats import ttest_rel,binom
def stat():
    vals=[x for i in range(4)for x in load(f'tune_{i}')]
    results=[x for i in range(4)for x in load(f'final_{i}')]
    assert len(results)==480 and len(vals)==2400
    rd={}
    for s in results:
        key=[s[k]for k in ('task','method','r')]
        q=[z for z in vals if all(z[k]==s[k]for k in ('task','method','r'))]
        assert len(q)==5
        a=min(q,key=lambda y:float(y['val0'])+float(y['val1']))
        assert a['eta']==s['eta']
        rd[tuple(key)]=float(s['loss'])
    assert len(rd)==480
    ps=[];pt=[]
    raw=load('primary')
    for s in raw:
        def vec(k):return np.array([rd[s["task"],s[k],str(r)]for r in range(20)])
        m,b=vec('method'),vec('base')
        d=b-m
        w=sum(d>0);l=sum(d<0)
        assert int(s['win'])==w and int(s['loss'])==l
        ps.append(min(1.,2*binom.cdf(min(w,l),w+l,.5)))
        pt.append(ttest_rel(m,b).pvalue)
        assert abs(float(s['gain'])-np.mean(d))<1e-12
    def corrected(p):
        j=np.argsort(p)
        return np.minimum(1,np.maximum.accumulate(np.array(p)[j]*np.arange(24,0,-1))[np.argsort(j)])
    for v,a,b in zip(raw,corrected(pt),corrected(ps)):
        assert abs(float(v['pt_adj'])-a)<1.e-9 and abs(float(v['ps_adj'])-b)<1.e-9
        sign=np.sign(float(v['gain']))
        flag=sign if max(a,b)<.05 and sign==np.sign(int(v['win'])-int(v['loss']))else 0
        assert int(v['supported'])==flag
    print('paired Holm tests checked',len(raw))
    cand=[x for j in range(4)for x in load(f'budget_val_{j}')]
    runs=load('budget_result')
    assert len(cand)==1600 and len(runs)==160
    for s in runs:
        block=[u for u in cand if u['method']==s['method']and u['r']==s['r']]
        a=min(block,key=lambda q:float(q['val0'])+float(q['val1']))
        assert len(block)==10 and (s['eta'],s['steps'],s['decay'])==(a['eta'],a['steps'],a['decay'])
    reruns=0
    for old,cs in [(True,results),(False,runs)]:
        for s in cs:
            task=0 if not old else int(s['task'])
            if int(s['r'])!=(0 if old else 20):continue
            tr,_,ts=split(task,int(s['r']))
            result,_=run(task,tr,ts,int(s['r']),2,s['method'],float(s['eta']),
                         limit=None if old else int(s['steps']),decay=False if old else bool(int(s['decay'])))
            assert np.isclose(float(s['loss']),result['loss'],atol=1e-12,rtol=1e-9)
            reruns+=1
    print('validation choices and',reruns,'full repeats checked')
def check(task):
    t=stepcount(task)//3
    f=f'{task}_0_{t}.npz'
    with np.load(OUT/('s_'+f))as state:
        U,V,vu,vv=[state[k]for k in ('U','V','vU','vV')]
        eta=float(state['eta'])
    (x,y),_,_=split(task,0);n=len(x)
    G,Q,J=build(task,x,y,U,V)
    h,z,p,d=forward(task,x,y,U,V)
    rng=np.random.default_rng(121)
    A=rng.normal(size=U.shape);C=rng.normal(size=V.shape)
    v=np.r_[A.ravel(),C.ravel()]
    e=1e-6
    def fw(s):return forward(task,x,y,U+s*e*A,V+s*e*C)
    fd=(fw(1)[1]-fw(-1)[1])/(2*e)
    err1=np.max(abs(fd-J@v))
    curv=np.sum((fw(1)[2]-fw(-1)[2])*fd)/(2*e)
    assert abs(curv-(Q@v)@(Q@v))<=1e-7*max(1,abs(curv))
    g=grad(x,h,d/n,V)
    assert abs(np.r_[g[0].ravel(),g[1].ravel()]-G.mean(0)).max()<1.e-10
    assert err1<1.e-7
    # Verify the low-rank sample scores by explicit parameter gradients.
    Z,D,j,c=sketch(task,x,h,p,(d@V[:-1].T)*(1.-h*h),d,V,rng)
    R=(c[:,None,:]@J[j]).squeeze(1)
    assert abs(R@R.T-Z).max()<1e-9 and abs(G@R.T-D).max()<1e-9
    # Check the nonlinear discrete function identity including both remainder signs.
    ix=rng.integers(len(x),size=B)
    du,dv=grad(x[ix],h[ix],d[ix]/B,V)
    step=np.r_[(MOM*vu-eta*du).ravel(),(MOM*vv-eta*dv).ravel()]
    minus=forward(task,x,y,U-vu,V-vv)[1]
    plus=forward(task,x,y,U+MOM*vu-eta*du,V+MOM*vv-eta*dv)[1]
    res1=plus-z-J@step
    res0=minus-z+J@np.r_[vu.ravel(),vv.ravel()]
    actual=(1+MOM)*z-MOM*minus-eta*(J@G[ix].mean(0))+res1+MOM*res0
    assert abs(actual-plus).max()<1.e-10
    # Impulse recursion and characteristic function formula at all nonnegative eigenvalues.
    with np.load(OUT/('probe_'+f))as a:
        lam=a['lam']
        F,Fbar,eps,mask=response(lam,eta,stats=True)
        theta=np.arccos(np.clip((1+MOM-eta*lam)/(2*np.sqrt(MOM)),-1,1))
        rot=(theta>0)&(theta<np.pi)
        k=np.arange(1,L+1)
        curve=MOM**((k-1)*.5)*np.sin(k*theta[rot,None])/np.sin(theta[rot,None])
        assert abs(F[rot]-(curve**2).mean(1)).max()<1e-8
        assert np.all(abs(F[mask]/Fbar[mask]-1)<=eps[mask]+1e-9)
        q=a['winFull']
    # Same first stochastic draw and 15 full deterministic updates as the GPU.
    u=np.random.default_rng(185000000+task*100000+t).random((128,B))[0]
    j=np.searchsorted(np.cumsum(q),u)
    xs=x[j];ys=y[j]
    def path(j,w):
        a,b=U,V;v,l=vu,vv
        vals=[]
        for it in range(L):
            X,Y,scale=(x[j],y[j],w)if it==0 else(x,y,1./n)
            hidden,_,_,d=forward(task,X,Y,a,b)
            g,h=grad(X,hidden,scale*d,b)
            v=MOM*v-eta*g;l=MOM*l-eta*h
            a=a+v;b=b+l
            vals.append(score(task,forward(task,x,y,a,b)[1],y)[0])
        return np.array(vals)
    direct=path(j,1/(n*B*q[j,None]))-path(np.arange(n),1/n)
    with np.load(OUT/('outcome_'+f))as a:err2=abs(direct-a['winFull'][:,0]).max()
    assert err2<1e-5
    print(task,'J and CPU-vs-GPU errors',err1,err2)
def geometry():
    for t in (1,2,3,4,8,16):
        l=np.array([.2,2.,4.,8.])
        e=.1
        f=response(l,e,'finite',t)
        b=MOM
        second=1+b-e*l
        a0=np.vstack([np.diag(second),np.eye(4)])
        A=np.column_stack((a0,np.vstack((-b*np.eye(4),np.zeros((4,4))))))
        impulse=np.eye(8)[:,:4]
        v=np.zeros((4,4))
        for k in range(t):
            v+=impulse[:4].T@np.diag(l)@impulse[:4]/t
            impulse=A@impulse
        assert abs(v-np.diag(f*l)).max()<1e-10
    # Check the exact unnormalized infinite-horizon identity.
    f=response(l,e,'finite',2000)
    assert abs(l*f*2000-(1+b)/(e*(1-b)*(2*(1+b)-e*l))).max()<1.e-9
if __name__=='__main__':
    stat();geometry()
    for i in range(3):check(i)
    print('PASS')
