"""Independent posterior trial with shared prefixes and differently informed teachers."""
from common import *
from period_store import dump,load
from posterior_gate import AMP,coupling
from posterior_moments import polynomials
import period_readout as pr
K=12
TGRID=(.0025,.03,.12,.72)
R=24
CASES=[(m,i,u)for u in range(R)for i in (1,2,0,3)for m in (1,2,3)]
BASE=ROOT/'origin_cache'
def key(m,i,u):return f'{m}_{i}_{u:02d}.npz'
def sample(*c):return BASE/('sample_'+key(*c))
def models(*c):return ROOT/'origin_models'/key(*c)
def scores(*c):return ROOT/'origin_scores'/key(*c)
def seed(m,i,u):return 1910000000+10000000*i+2500000*m+50000*u
def create(n,m,b,tau,train):
    import origin_project as op
    import origin_minimum as om
    import origin_supervise as osup
    import efficiency_data as ed
    import period_tangent_bound as pt
    from period_bounded import simulate
    from rbteacher import teacher_law,conditional_gate,posterior_mean
    rows=[]
    for j in range(0,n,256):
        N=min(n-j,256)
        d=op.draws(N,K,m,b+j//256)
        t=coupling(np.random.default_rng(b+1000+j//256).normal(size=N))[0]
        P,Q=polynomials(t/AMP,6)
        z=dict(theta=t)
        if train:
            y,q,u=simulate(d,m,t,tau)
            path=ed.shape_stats(d[7],q,d[3],d[2],m,t,tau)
            z['label_hard']=P[:,:2]
            z['label_rb']=posterior_mean(path)[:,:2]
        if (not train) or j<2048:
            obs,s=op.labels(d,m,t,tau)
            if train:
                assert np.max(abs(obs-y))<1.e-7
                assert np.max(abs(path[:,0]+t*path[:,1]-s['path']))<1.e-7
            y=obs
            law=osup.static_law(d,m,y,tau)
            B=conditional_gate(law,-law[:,1])[:,:2]
            def apply(mat,l):
                return P[:,:2]+(mat@(AMP*l[:,None]*Q-P)[...,None])[...,0]
            keys=['origin','joint']
            if train:
                a,s['minimum']=pt.generate(d,m,t,tau,mode='all')
                a2,s['reduced']=om.labels(d,m,t,tau)
                assert max(abs(a-obs).max(),abs(a2-obs).max())<1.e-7
                keys+=['minimum','reduced','sensor','naive','heat','fixed']
                known=teacher_law(d,m,y,tau)
                C=conditional_gate(known,-known[:,1])[:,:2]
                last=d[8][:,-1,:,-2:].sum(2)
                last[ed.mask(d),1]=0.
                velocity=pt.resonant_speed(d,m,y,tau)
                ell=s['fixed']-np.einsum('ni,ni->n',last,velocity[:,-1])
                E=ed.proxies(d,m,tau)['energy']
                D=conditional_gate(known,np.maximum(E,-known[:,1]))[:,:2]
                z.update(label_incumbent=apply(D,ell),label_oldall=apply(C,s['minimum']),
                       label_old=apply(C,s['fixed']),label_oldjoint=apply(C,s['joint']),
                       label_all_own=apply(D,s['minimum']),label_teacher=posterior_mean(law)[:,:2],
                       label_oldteacher=posterior_mean(known)[:,:2])
            for k in keys:
                z['label_'+k]=apply(B,s[k])
                z['score_'+k]=s[k]
            if train:
                v=z['label_origin'].copy()
                v[:,0]=AMP*Q[:,0]*s['origin']
                z['label_weak']=v
                z['score_path']=s['path']
            else:
                z['check_aux']=np.column_stack([law[:,0],law[:,1],ed.mask(d),d[6],d[5][:,0],d[4][:,1]])
        z['obs']=y
        rows.append(z)
    agg={k:np.concatenate([r[k] for r in rows if k in r])for k in rows[0]}
    assert all(len(v)==(2048 if train and k not in ('obs','theta','label_hard','label_rb')else n)for k,v in agg.items())
    agg.update(m=m,seed=b,tau=tau,amp=AMP,y=pr.features(agg.pop('obs'),m,tau))
    return agg
def combine(tr,te):
    return {p+k:v for p,w in [('tr_',tr),('te_',te)]for k,v in w.items()}
def read_data(case,train):
    d=load(sample(*case))
    p='tr_' if train else 'te_'
    out={k[len(p):]:v for k,v in d.items()if k.startswith(p)}
    assert seed(*case)+(0 if train else 12000)==int(out['seed'])
    return out
def run(worker=0,total=1):
    assert 0<=worker<total
    for j,c in enumerate(CASES):
        if j%total!=worker or sample(*c).exists():continue
        m,i,u=c
        s=seed(*c)
        t=time.perf_counter()
        tr=create(8192,m,s,TGRID[i],True)
        te=create(8192,m,s+12000,TGRID[i],False)
        dump(sample(*c),combine(tr,te))
        print(j,c,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
