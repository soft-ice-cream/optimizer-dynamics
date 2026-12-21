"""Independent training and test records. No hidden states at inference."""
from common import *
from slowpair_data import many,extract
from period_store import load,dump
DESIGNS=[(K,m,la)for K,la in ((12,.03),(12,.36),(12,1.),(12,8.64),(48,.1),(48,1.))for m in (1,2,3)]
MAIN=['raw','rb','crn','teacher','prior','mid','large','mixture']
MECH=['unit','per','partial','duo','iid']
REPEAT=24
def path(i,u):return ROOT/'slowpair_cache'/f'train_{i:02d}_{u:02d}.npz'
def propose(d,m,la):
    from gram_sensor import gaussian,mask
    x,_,z,*_=gaussian(d,m,la)
    return dict(x=x,V=d[6]**2,proxy=z,D=d[2]*d[3],v=d[5],shared=mask(d))
def sample(n,K,m,la,seed,plan):
    from gram_engine import sample,simulate_one,AMP
    from rbtheta import posterior
    d,t=sample(n,K,m,seed)
    y,_,h=simulate_one(d,m,t,la/K,False,plan in ('all','rb'))
    out=dict(y=y,t=t)
    if plan in ('all','rb'):
        u,w=posterior(np.column_stack([h[:,0]+AMP*t*h[:,1],-h[:,1]]),AMP,32)
        out['rb']=(w*u).sum(1)
    if plan in ('all','fit','crn','test'):
        out['ant']=simulate_one(d,m,-t,la/K,False,False)[0]
    if plan in ('all','fit'):
        out.update(propose(d,m,la))
    return dict(**out,K=K,m=m,la=la)
def package(K,m,la,s,plan='all',n=2048,batch=256):
    from slowpair_data import pack
    from slowpair_head import predict
    from slowpair_data import STYLES
    from mixture_limit import prior_posterior_moments
    from posterior_gate import AMP
    if n%batch:raise ValueError
    arr=[]
    for j in range(n//batch):
        z=sample(batch,K,m,la,s+j,plan)
        y=z['y']
        if plan=='test':
            r=pack(z,s+2000+j,False,'base',('large','mid'))
            r['mixture']=np.stack([prior_posterior_moments(x,m,la/K,estimator='band')[0]/AMP for x in (y,z['ant'])],1)
        elif plan in ('fit','all'):
            if 'rb' not in z:z['rb']=z['t']
            r=pack(z,s+2000+j,True,'base',('partial','duo','iid')if plan=='all'else ())
        else:
            p,c=extract(y,m,la,'base')
            r=dict(p=p,c=c,t=z['t'])
            if plan=='crn':r['q'],r['h']=extract(z['ant'],m,la,'base')
            if plan=='rb':r.update(rb=z['rb'])
        if plan in ('teacher','all'):r['teacher']=predict(y,m,la,**STYLES['large'])
        arr.append(r)
    r={k:np.concatenate([d[k]for d in arr])for k in arr[0]}
    if not all(np.isfinite(z).all()for z in r.values()):raise ArithmeticError
    return r
def trial(i,u):
    K,m,la=DESIGNS[i]
    s=3300000000+1000000*i+20000*u
    d=package(K,m,la,s)
    e=package(K,m,la,s+10000,'test',4096)
    return dict(i=i,u=u,K=K,m=m,la=la,seed=s,train=d,test=e)
def generate(worker,total,start=0,stop=len(DESIGNS)):
    for i in range(start,stop):
        ts=time.perf_counter();num=0
        for u in range(REPEAT):
            if u%total!=worker or path(i,u).exists():continue
            dump(path(i,u),trial(i,u))
            num+=1
            if num==1:print(i,u,'first',round(time.perf_counter()-ts,2),flush=True)
        if num:print(i,num,'done',round(time.perf_counter()-ts,2),flush=True)
def check():
    from modalnet_data import batch
    from slowpair_data import pack
    rows=[]
    for i,(K,m,la)in enumerate(DESIGNS):
        s=3280000000+100000*i
        d=package(K,m,la,s,'all',n=256)
        p=batch(256,K,m,la,s,True)
        r=pack(dict(**p,K=K,m=m,la=la),s+2000)
        base=max(np.max(abs(q-d[k]))for k,q in r.items())
        row=dict(i=i,K=K,m=m,la=la,base=base)
        for plan in ('fit','crn','rb','raw','teacher'):
            q=package(K,m,la,s,plan,n=256)
            err=max(abs(v-d[k]).max()for k,v in q.items()if k!='rb' or plan=='rb')
            row[plan]=err
        tt=package(K,m,la,s,'test',256)
        diff=max(abs(tt[k]-d[k]).max()for k in ('p','c','q','h','t'))
        row['test']=max(diff,abs(tt['extlarge'][:,0]-d['teacher']).max())
        rows.append(row)
    print(len(rows),max(max(list(r.values())[4:])for r in rows))
    assert max(max(list(r.values())[4:])for r in rows)<1.e-9
    save('slowpair_study_check',rows)
if __name__=='__main__':
    if len(sys.argv)==1:check()
    else:generate(*map(int,sys.argv[1:]))
