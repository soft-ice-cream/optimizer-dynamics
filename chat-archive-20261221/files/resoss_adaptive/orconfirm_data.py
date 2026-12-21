"""Prepare isolated training records for the 24 x 12 independent confirmations."""
from common import HERE,ROOT,np,time,sys
from period_store import dump,load
import hashlib
from pathlib import Path
K, BATCH, N, NTEST, R=12,256,2048,8192,24
AMP=.8
DURATIONS=(.0025,.03,.12,.72)
METHODS=('reduced','minimum','origin','hard')
ALL=(*METHODS,'analytic')
DESIGN=[(m,i,u) for u in range(R) for i in range(4) for m in (1,2,3)]
HASH='1927B309B578DFE1AFCE8098EA214D6BAEC0C3EFADF8BC1D0097FCBF915B1D00'

def key(c):
    return '%d_%d_%02d.npz'%c
def base(c):
    m,i,u=c
    return 2050000000+8000000*i+2000000*(m-1)+50000*u
def cache(c):
    return ROOT/'orconfirm_cache'/key(c)
def fitted(c):
    return ROOT/'orconfirm_models'/key(c)
def scored(c):
    return ROOT/'orconfirm_scores'/key(c)
def check_design():
    used=[]
    for c in DESIGN:
        b=base(c)
        for k,n in [(0,N),(1000,N),(10000,NTEST),(11000,NTEST)]:
            used.extend(range(b+k,b+k+n//BATCH))
        used.extend([b+3000,b+3001])
    assert len(used)==len(set(used))==82*len(DESIGN)
    assert min(used)>=2050000000 and max(used)<2090000000
    src=(HERE/'orconfirm_protocol.md').read_bytes().replace(b'\r\n',b'\n')
    if HASH not in [hashlib.sha256(blob).hexdigest().upper() for blob in [src,src.replace(b'\n',b'\r\n')]]:
        raise ValueError('Protocol hash mismatch')
def sample(m,s,tau):
    import period_core as pc
    d=pc.draws(BATCH,K,m,s,tau)
    t=np.random.default_rng(s+1000).uniform(-AMP,AMP,size=BATCH)
    return d,t
def pol(t):
    z=t/AMP
    return np.column_stack([z,.5*(3*z*z-1.)])
def stable(law,theta,score,check=False):
    from efficiency_audit_stable import stable as solve
    assert law.shape==(len(score),3)
    h,k=law[:,0],-law[:,1]
    solve_n=lambda n:solve(h,k,k,theta/AMP,score,degree=2,count=6,order=n)
    r=solve_n(48)
    err=abs(solve_n(72)-r).max() if check else 0.
    assert np.all(np.isfinite(r)) and np.isfinite(err)
    return r,err
def training(c):
    import origin_project as op
    import origin_minimum as om
    from origin_supervise import static_law
    import period_tangent_bound as pt
    m,i,u=c
    s=base(c)
    tau=DURATIONS[i]
    output=[]
    worst=np.zeros(3)
    for j in range(N//BATCH):
        d,t=sample(m,s+j,tau)
        yr,sr=om.labels(d,m,t,tau)
        ym,sm=pt.generate(d,m,t,tau,mode='all')
        yo,so=op.labels(d,m,t,tau)
        worst[0]=max(worst[0],abs(yr-ym).max(),abs(yo-ym).max())
        if j==0:
            _,off=om.labels(d,m,t,tau,'none')
            worst[1]=max(worst[1],abs(off-sm).max())
        law=static_law(d,m,ym,tau)
        block={'y':ym,'theta':t,'hard':pol(t)}
        for k,v in [('reduced',sr),('minimum',sm),('origin',so['origin'])]:
            block[k],err=stable(law,t,v,j==0)
            worst[2]=max(worst[2],err)
            block['score_'+k]=v
        output.append(block)
    assert worst[0]<1.e-7 and worst[1]<1.e-7
    r={k:np.concatenate([v[k]for v in output])for k in output[0]}
    r.update(seed=s,case=c,tau=tau,check=worst,hash=HASH)
    return r
def assigned(worker,total):
    assert 0<=worker<total
    check_design()
    for j,c in enumerate(DESIGN):
        if j%total==worker:yield j,c
def run(worker=0,total=1):
    for j,c in assigned(worker,total):
        if cache(c).exists():continue
        t=time.perf_counter()
        d=training(c)
        dump(cache(c),d)
        if j%(6*total)<total:
            print(j,c,round(time.perf_counter()-t,3),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
