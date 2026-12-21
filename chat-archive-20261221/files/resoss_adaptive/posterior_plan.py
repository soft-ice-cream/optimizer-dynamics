"""Independent continuous-coupling posterior trials. Nuisance variables stay in the training API."""
from posterior_data import *
from period_bounded import simulate
import hashlib
R=24
N=2048
LARGE=8192
TEST=8192
K=12
CASES=[(m,u) for u in range(R)for m in range(1,4)]
DEST=ROOT/'posterior_models'
RES=ROOT/'posterior_scores'
def seed(m,u):
    if (m,u)not in CASES:raise ValueError('Unknown case')
    return 1640000000+10**7*m+10**5*u
def src(m,u):return STORE/f'bound_{m}_{u}.npz'
def models(m,u):return DEST/f'b_{m}_{u}.npz'
def outputs(m,u):return RES/f'b_{m}_{u}.npz'
def block(n,m,origin,fit=False):
    from period_bounded import labels
    import period_tangent_bound as pt
    obs=[];params=[];motion=[];hidden=[]
    for j in range(0,n,256):
        size=min(256,n-j)
        d=draws(size,K,m,origin+j//256)
        z=np.random.default_rng(origin+1000+j//256).standard_normal(size)
        theta,r=coupling(z)
        if fit and j<N:
            y,zs,peak=labels(d,m,theta)
            for mode,key in [('smooth','tangent'),('all','minimum')]:
                b,l=pt.generate(d,m,theta,mode=mode)
                if np.max(abs(y-b))>1.e-9:raise AssertionError('Mismatched integrator')
                zs[key]=l
            hidden.append(dict(**{k:r*a for k,a in zs.items()},**proxies(d,m)))
        else:
            y,q,_=simulate(d,m,theta)
            peak=abs(q).max((1,2,3))
        obs.append(y);params.append(z);motion.append(peak)
    Y=np.concatenate(obs);z=np.concatenate(params);theta,r=coupling(z)
    out=dict(z=z,theta=theta,jac=r,peak=np.concatenate(motion))
    out.update(**{'y_'+k:v for k,v in pr.features(Y,m).items()})
    if fit:out.update(**{k:np.concatenate([a[k]for a in hidden])for k in hidden[0]})
    return out
def build_case(m,u):
    s=seed(m,u)
    data=dict(m=m,u=u,seed=s)
    data.update(train=block(LARGE,m,s,True),test=block(TEST,m,s+20000,False))
    dump(src(m,u),data)
def select(data,test=False,n=N):
    a=data['test' if test else 'train']
    L=TEST if test else n
    if L>len(a['z']):raise ValueError('Too many records')
    return dict(y={k[2:]:v[:L] for k,v in a.items()if k.startswith('y_')},
                m=int(data['m']),amp=AMP,K=K,seed=int(data['seed']),
                **{k:v[:L]for k,v in a.items()if not k.startswith('y_')and len(v)>=L})
def identity():
    names=['period_core','period_readout','period_shift','period_bounded','period_tangent_bound',
           'period_flow_kernel','posterior_data','posterior_plan','posterior_gate']
    return {k:hashlib.sha256((HERE/(k+'.py')).read_bytes()).hexdigest()for k in names}
def run():
    sig=identity()
    name='posterior_bound_sources'
    if (ROOT/(name+'.json')).exists():
        if read(name)!=sig:raise RuntimeError('Source identity changed, check local data')
    else:record(name,sig)
    for m,u in CASES:
        if src(m,u).exists():continue
        start=time.perf_counter()
        build_case(m,u)
        assert sig==identity()
        print(m,u,'time',round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':run()
