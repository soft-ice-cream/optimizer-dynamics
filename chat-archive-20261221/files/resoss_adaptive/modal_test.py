"""Five independent evaluations with two additional Hamiltonians."""
from modal import *
import paired_stats as ps
from concurrent.futures import ProcessPoolExecutor
REPS=16
CONFIG=[('pend','pendulum',.06,.25,32),('flip','pendulum',.06,.5,128),
        ('quart','quartic',.06,1.,64),('quart_half','quartic',.06,.5,128),('quart_short','quartic',.015,1.,128)]
def tests(name):
    if name=='pend':return 'cyc3',('raw','other_charge','wrong3','hand1')
    if name=='flip':return 'sign5',('sign_raw','cyc5','wrong_sign','hand2')
    return 'cyc5',('raw','other_charge','wrong','hand2','omit')
def analytic(x,eps,lam):
    # Remove the predicted secular drift in the scalar impulse only. Anchor remains observed.
    m=3
    h=hs.harmonic(x,m)@TRAP
    x1,x2=(abs(x)**2).transpose(2,0,1)
    I,J=x1.mean(1),x2.mean(1)
    a,b=np.sqrt(I),np.sqrt(J)
    v1,v2=np.einsum('ntj,t->nj',np.angle(x[:,1:]*x[:,:-1].conj()),B).T
    k=.62*eps*lam
    v1-=.75*k*(I+2*J);v2-=.75*k*(J+2*I)
    real=m*a**m*b*v1+a**m*b*v2
    imag=.5*m*a**(m-2)*b*(x1@SLOPE)-.5*a**m*(x2@SLOPE)/b
    return (h*(real+1j*imag))**2
def build(job):
    i,j=job
    name,case,eps,lam,n=CONFIG[i]
    dst=ROOT/'modal'/f'{name}_{j:02d}.npz'
    if dst.exists():
        with np.load(dst,allow_pickle=False) as f:assert 'on__cyc5' in f
        return
    start=time.perf_counter()
    trainseed=390000000+i*1000000+j*30000
    models=learn(trainseed,case,eps,lam,extended=True)
    data={}
    for t,env in enumerate(('off','on','even') if case=='quartic' else ('off','on')):
        s=400000000+i*10000000+j*500000+t*100000
        x=measured(16384,s,case,eps,0. if t==0 else lam,name=='flip',even_only=t==2)
        out,degree=predict(x,models,case)
        if case=='quartic':
            out['corrected']=analytic(x,eps,lam);degree['corrected']=2
        r=np.exp(2j*np.pi*np.random.default_rng(s+23000).random((len(x)//n,100,n)));r[:,0]=1.
        for d in (1,2):
            keys=[key for key in out if degree[key]==d]
            y=np.column_stack([out[key] for key in keys])
            assert np.isfinite(y).all()
            p=ps.choices(y,n,r**d)
            for idx,key in enumerate(keys):
                data[env+'__'+key]=p[:,:,idx]
    np.savez_compressed(dst,**data)
    key,refs=tests(name)
    print(name,j,round(time.perf_counter()-start,2),{k:round(float((data['on__'+k][:,0]<=5).mean()),3) for k in [key,*refs]},flush=True)
def comps(name,env,keys):
    key,ref=tests(name)
    if env.endswith('_on'):
        for k in keys:
            if k!=key:yield key,k,k in ref and env=='cal_on'
def summary():
    records={}
    for name,case,eps,lam,n in CONFIG:
        for j in range(REPS):
            with np.load(ROOT/'modal'/f'{name}_{j:02d}.npz',allow_pickle=False) as obj:
                for tag in obj.files:
                    env,key=tag.split('__')
                    p=obj[tag]
                    assert p.shape==(16384//n,2)
                    for t,k in enumerate(('cal','blind')):records.setdefault((name,k+'_'+env,key),[]).append(p[:,t])
    assert all(len(q)==REPS for q in records.values())
    ps.write_data('modal',records)
    assert ps.rate_stats('modal',ps.read_data('modal'),comps)==23
def run():
    (ROOT/'modal').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(build,[(i,j) for j in range(REPS) for i in range(5)]))
    summary()
if __name__=='__main__':run()
