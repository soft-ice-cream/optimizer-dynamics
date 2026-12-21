"""Frozen public-oscillator comparison. See markov_protocol.md."""
from common import *
from markov_response import fit,training,coefficients
from markov_rivals import evaluate,pair,identify,lifted_fit
from markov_neural import fit as neural
from markov_periodic import sample
from markov_eval import prepared,measure
from markov_bound import integrate
from markov_envelope import estimate
from period_store import dump,load

BUDGET=(1024,10000)
R=24
TEST=192
CASES=[(n,r)for r in range(R)for n in BUDGET]
LENGTHS=(1,10,100)
COMPS=[('N',k)for k in ['O','G','R','P','I','A']]+[('NF','OF'),('P','B')]
def seed(n,r):return 3510000000+2000000*BUDGET.index(n)+50000*r
def modelpath(n,r):return ROOT/'markov_models'/f'fit_{n}_{r:02d}.npz'
def scorepath(n,r,T):return ROOT/'markov_scores'/f'eval_{n}_{r:02d}_{T}.npz'
def unpack(model):
    return {k:v.item() if v.ndim==0 else v for k,v in model.items()}
def weights(n,r):
    b=load(modelpath(n,r))
    assert int(b.pop('seed'))==seed(n,r)
    return {k:unpack(v)for k,v in b.items()}

def train(data,init):
    t,x,y,z=data
    obs=t,x,y,None
    b={};logs=[]
    def learn(k,fn,*args,**kw):
        start=time.perf_counter()
        bg=fn(*args,**kw);sec=time.perf_counter()-start
        if not np.isfinite(bg['coef']).all():raise ArithmeticError('Nonfinite '+k)
        b[k]=bg
        hist=bg.get('history')
        logs.append(dict(key=k,secs=sec,scale=bg['scale'],rms=bg['err'][-1]if len(bg['err'])else bg.get('sigma',0.),
            steps=len(bg['err']),nfev=int(hist[:,4].sum())if hist is not None else 0,
            status_max=int(hist[:,5].max())if hist is not None else 0))
    learn('N',neural,data,True,seed=init)
    learn('O',neural,obs,False,seed=init)
    learn('G',neural,data,True,motion=0,seed=init)
    learn('R',neural,(t,x,y,z[:,::-1].copy()),True,seed=init)
    learn('NF',neural,data,True,seed=init,penalty=1.e-5)
    learn('OF',neural,obs,False,seed=init,penalty=1.e-5)
    learn('P',fit,*data,order=3)
    learn('B',fit,*obs,order=3)
    learn('p2',fit,*data,order=2)
    learn('b2',fit,*obs,order=2)
    learn('A',pair,data,order=3,hidden=True)
    learn('A0',pair,data,order=3,hidden=False)
    learn('I',identify,data,True)
    learn('I0',identify,obs,False)
    learn('T2',fit,*data,order=3,motion=2)
    learn('T4',fit,*data,order=3,motion=4)
    learn('F4',fit,*data,order=4,mode='plain')
    learn('L2',lifted_fit,data,degree=3,rank=2)
    learn('L4',lifted_fit,data,degree=4,rank=4)
    return b,logs

def optional(b,T):
    v=integrate(b,T,n=80,model=evaluate)
    if b['mode']=='orbit'and b['noise']=='shape':
        v.update(envelope=estimate(b,T),fine=estimate(b,T,256))
    else:v.update(envelope='',fine='')
    return v

def evaluate_one(d,b):
    # All fitted models here are even in both parameter signs.
    r={'actual':measure(d,d['raw']),'reference':measure(d,d['alt'])}
    for k,m in b.items():
        if m['mode']=='raw':raise ValueError('Need full quadrant integration')
        v=coefficients(*evaluate(d['t'],m))@d['natural']
        r[k]=measure(d,v)
    return r
def summary(rows):
    return {'fields':np.array(list(next(iter(rows[0].values())))),
            'keys':np.array(list(rows[0])),
            'values':np.array([[list(z.values())for z in q.values()]for q in rows])}
def study(n,r):
    s=seed(n,r);start=time.perf_counter()
    if not modelpath(n,r).exists():
        d=training(s,n)
        gen=time.perf_counter()-start
        b,logs=train(d,s+8000)
        save(f'markov_fit_{n}_{r:02d}',[dict(n=n,r=r,seed=s,sim=gen,**g)for g in logs])
        dump(modelpath(n,r),dict(seed=s,**b))
        print('fit',n,r,round(time.perf_counter()-start,3),flush=True)
    b=weights(n,r)
    for T in LENGTHS:
        if scorepath(n,r,T).exists():continue
        t,x=sample(s+10000+T,TEST,T)
        rows=[];numerics=[]
        for j in range(TEST):
            d=prepared(x[j],t[j],order=9)
            q=evaluate_one(d,b)
            if j<2:
                alt=prepared(x[j],t[j],order=14,stop=10.,span=.8,tail=True)
                z=evaluate_one(alt,b)
                for k in q:
                    numerics.append(dict(n=n,r=r,T=T,key=k,i=j,**{g:abs(q[k][g]-z[k][g])for g in q[k]}))
            rows.append(q)
        y=summary(rows)
        if not np.isfinite(y['values']).all():raise ArithmeticError('Nonfinite scores')
        save(f'markov_num_{n}_{r:02d}_{T}',numerics)
        prs=[dict(n=n,r=r,T=T,key=k,**optional(m,T))for k,m in b.items()]
        save(f'markov_bound_{n}_{r:02d}_{T}',prs)
        dump(scorepath(n,r,T),dict(seed=s+10000+T,t=t,**y))
        print('score',n,r,T,round(time.perf_counter()-start,2),flush=True)
def verify():
    t0=3519000000;out=[]
    for n in BUDGET:
        d=training(t0+n,n)
        t,x=sample(t0+n+15000,24,100)
        b,logs=train(d,t0+1000+n)
        path=ROOT/'markov_cache'/f'check_{n}.npz'
        dump(path,b)
        v={k:unpack(m)for k,m in load(path).items()}
        for k,m in v.items():
            r,q=evaluate(t,m)
            u,w=evaluate(t*np.array([-1.,1.]),m)
            y,z=evaluate(t*np.array([1.,-1.]),b[k])
            diff=max(abs(r-y).max(),abs(r-u).max(),abs(q-z).max(),abs(q-w).max())
            mineig=np.min(np.linalg.eigvalsh(q))
            assert diff<1.e-10 and mineig>0.
            if k in ('N','O','I','A','T4','P'):print(n,k,diff,mineig,optional(m,100),flush=True)
            out.append(dict(n=n,key=k,export_parity=diff,mineig=mineig))
        for j in range(3):
            l=evaluate_one(prepared(x[j],t[j],9),v)
            assert l['I']['tv']<1.e-7 and l['actual']['tv']==0.
    save('markov_study_check',out)
def run(worker=0,total=1):
    for i,item in enumerate(CASES):
        if i%total==worker:study(*item)
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='check':verify()
    else:run(*map(int,sys.argv[1:]))
