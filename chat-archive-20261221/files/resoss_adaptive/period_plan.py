"""Fixed seeds, model identifiers and independent simulator draws for the physical benchmark."""
from period_work import *
import hashlib
REPS=24
TRAIN=2048
RISK=8192
K=12
CAL=399
TEST=400
POS=24
MIX=(256,128,64)
THETA=.25
CASES=[(m,u)for u in range(REPS)for m in [1,2,3]]
REG=['path','hybrid','global','smooth']
INFO=['path','hybrid','local','global','shift','smooth','fast','average','coarse','coarse_shift']
CLASS=['paired','paired_third','independent']
NEURAL=REG+[k+'_info' for k in INFO]+CLASS+[k+'_ce' for k in CLASS]+['smooth_skip','paired_skip_ce']
ALL=NEURAL+['analytic','radial','ridge_smooth','ridge_paired']
BASE=['path_info','global_info','analytic','paired','paired_ce']
MAIN='smooth_info'
CACHE=ROOT/'period_cache'
MODEL=ROOT/'period_models'
SCORES=ROOT/'period_scores'
def seed(m,u):
    assert (m,u)in CASES
    return 1500000000+10**7*m+10**5*u
def trainfile(m,u):return CACHE/f'fit_{m}_{u}.npz'
def riskfile(m,u):return CACHE/f'risk_{m}_{u}.npz'
def modelfile(m,u):return MODEL/f'network_{m}_{u}.npz'
def scorefile(m,u):return SCORES/f'stats_{m}_{u}.npz'
def make_test_label(n,m,start):
    import period_global_second as pg
    y=[];targets=[]
    for j in range(0,n,256):
        d=draws(min(256,n-j),K,m,start+j//256)
        a=physical(d,m,theta=0.)[0]
        base=pg.from_observations(d,m,a)
        target=combine(base,*global_parts(d,m,a,z=smooth(d,a)))
        y.append(a);targets.append(target)
    return dict(y=pr.features(np.concatenate(y),m),smooth=np.concatenate(targets))
def sourceid():
    names=['core','work','local_shift','global_shift','global_second','fast_rb','coarse','coarse_shift','shift','readout']
    return {v:hashlib.sha256((HERE/f'period_{v}.py').read_bytes()).hexdigest()for v in names}
def prepare(which='train'):
    ident=sourceid()
    cache='period_'+which+'_sources'
    if (ROOT/(cache+'.json')).exists():
        prev=read(cache)
        if prev!=ident:
            raise RuntimeError(('Source changed, verify cache',[(k,t)for k,t in prev.items()if ident[k]!=t]))
    else:record(cache,ident)
    for m,u in CASES:
        name=(trainfile if which=='train' else riskfile)(m,u)
        if name.exists():continue
        t=time.perf_counter()
        if which=='train':
            values=make(TRAIN,K,m,seed(m,u),theta=THETA,coarse=True,fast=True)
            assert np.max(abs(values['fast'][:,0]-values['smooth'][:,0]))<1.e-8
        else:
            values=make_test_label(RISK,m,seed(m,u)+1000)
        values['seed']=seed(m,u)
        assert sourceid()==ident
        dump(name,values)
        print(which,m,u,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':prepare('risk' if '--risk'in sys.argv else 'train')
