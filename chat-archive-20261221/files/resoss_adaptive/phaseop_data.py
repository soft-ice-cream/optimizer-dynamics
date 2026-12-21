"""Paired training paths for phase-mixture regression and likelihood evaluation."""
from phaseop import *
import phaseop_tangent as micro
from coframe_fit import visible
def design(m,i):
    K,nu,heat,tau=[(12,1.,.5,.72),(4,1.,.5,.72),(4,1.,.25,.72),(3,.5,.3,.72),
        (12,.35,.5,.72),(12,1.,1.,.72),(4,1.,.15,.48),(6,1.5,.3,.72),
        (12,0.,.5,.72),(12,1.,.5,.96),(2,1.,.25,.48),(3,1.,.2,.6),
        (2,.5,.2,.48),(16,.8,.15,.6),(3,1.,.5,.48),(6,1.,.12,.48)][i]
    return Spec(m=m,K=K,nu=nu,heat=heat,tau=tau)
def noiseless(z,t,d):
    n=len(t)
    return stack(physical(z,t,np.zeros((n,d.K,2,S)),np.zeros((n,d.K,S)),d,False)['end'])
def features(a,d):
    v=visible(a,d,'plain')
    s=a['W']@a['phasecov']@a['W'].transpose(0,2,1)
    b=a['bias']
    u=mv(a['W'],a['bias'])
    info=vector(u,s)
    features=np.column_stack([v,info])
    return features
def input_data(z,t,d):
    g,a=setup_curve(z,t,d)
    a['bias']=noiseless(z,t,d)-stack(a['last'])
    a['offset']=mv(a['W'],a['bias'])
    a['feature']=features(a,d)
    return g,a
def training_sample(z,t,d,a,g,e,c,extra=True):
    q=physical(z,t,e,c,d)
    x,y,v,r=values(a,g,d,q,c)
    p=mv(a['W'],a['bias'])
    x=x-p
    # E y = 0, E yy^T = I. x is now about a deterministic corrected curve.
    out=dict(raw=moments(x),full=correction(x,y),ref=moments(y),
             angle=q['phi'][:,-1],end=stack(q['end']),peak=q['peak'])
    if extra:
        out['thermal']=thermal_adjust(x,v,r,a)
        out['mixed']=out['thermal']-vector(0.*x,cross(v,r))
        out['micro'],out['microphase']=micro.corrected(x,r,z,t,e,c,q,d,a)
        # Temperature sign inversion leaves the same unobserved clock path.
        for label,f in (('minus',-c),('heat',c)):
            h=physical(z,t,-e,f,d)
            xx,yy,_,_=values(a,g,d,h,f)
            xx=xx-p
            for name,V in (('raw',moments(xx)),('full',correction(xx,yy))):
                out[label+'_'+name]=.5*(out[name]+V)
        # A cheap leave-in drift predictor without stripping the rapid modes.
        out['drift']=out['full']-vector(0.*x,cross(p,y))
    return out
def batch(z,t,d,s,reps,train):
    if not 1<=reps<=48:raise ValueError
    g,a=input_data(z,t,d)
    store={}
    for i in range(reps):
        e,c=draws(len(z),d,s+i)
        q=training_sample(z,t,d,a,g,e,c,extra=train and i==0)
        for k,v in q.items():store.setdefault(k,[]).append(v)
    res={k:a[k]for k in ('z','t','last','offset','feature')}
    for k,v in store.items():
        if k in ('angle','peak','end'):
            if not train:res[k]=np.stack(v,1)
            elif k=='peak':res[k]=v[0]
        else:
            res[k]=np.mean(v,axis=0)
            if len(v)>1:res['gap_'+k]=.5*(np.mean(v[::2],axis=0)-np.mean(v[1::2],axis=0))
    return res
def data(n,d,s,reps=1,train=True,bsize=1024):
    if n>bsize*192 or (reps>1 and reps%2):raise ValueError
    z,t=conditions(n,s)
    out=[]
    for k,i in enumerate(range(0,n,bsize)):
        out.append(batch(z[i:i+bsize],t[i:i+bsize],d,s+100*k+1,reps,train))
    result={k:np.concatenate([a[k]for a in out])for k in out[0]}
    if not all(np.isfinite(q).all()for q in result.values()):raise ArithmeticError('invalid data')
    return result
def file(m,i):return ROOT/'phaseop_cache'/f'dev_{m}_{i}.npz'
def init(m,i):return 3650000000+1000000*m+50000*i
def dev(m,start=0,end=16,n=8192,b=4096,r=4):
    tic=time.perf_counter()
    for i in range(start,end):
        if file(m,i).exists():continue
        d=design(m,i);s=init(m,i)
        a=data(n,d,s)
        q=data(b,d,s+22000,r,False)
        dump(file(m,i),dict(train=a,test=q))
        sig=np.mean(inner(q['full'],q['full'])-inner(q['gap_full'],q['gap_full']))
        print(m,i,round(time.perf_counter()-tic,1),'%.3g'%sig,*['%.3g'%inner(a[k],a[k]).mean()for k in ('raw','thermal','full','micro','microphase')],flush=True)
if __name__=='__main__':dev(*map(int,sys.argv[1:]))
