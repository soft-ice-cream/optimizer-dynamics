"""Names, seed ranges and inference helpers for the independent graph hold-out."""
from node_calibration import *
import hashlib
REPEATS=12
SIZES=(5,10)
SETTINGS=[(n,lam)for n in SIZES for lam in (1.,.5)]
SENSORS=('analog','bit')
TRAINED=('neural','raw','ablate')
N_TEST=1024
EPS0=.06
WEIGHTS=ROOT/'graph_weights'
SCORES=ROOT/'graph_scores'
def observe(y,sensor):
    if sensor=='bit':return np.where(y>=0.,1.,-1.)
    if sensor!='analog':raise KeyError(sensor)
    return y
def file(i,sensor,kind,setting=None):
    tail='' if setting is None else f'_{setting}'
    return WEIGHTS/f'{i:02d}_{sensor}_{kind}{tail}.npz'
def save_to(f,d):
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**d)
    tmp.replace(f)
def get(f):
    with np.load(f,allow_pickle=False) as z:return dict(z)
def test_set(i,setting):
    n,lam=SETTINGS[setting]
    return simulate(N_TEST,n,1280000000+100000*i+10000*setting,EPS0,lam)
def sign_hash(y):
    return hashlib.sha256(np.packbits((y>=0.).reshape(-1)).tobytes()).hexdigest()
def solve(s,H,lam,a=1.,b=1.):
    return edge_posterior(a*s,b*H,lam,init_prior=True)
def linear_outputs(y,W):
    a=y.reshape(len(y),-1)@W
    m,u=np.split(a,2,axis=-1)
    return (m.reshape(-1,T,S)@basis(S),u.reshape(-1,T,S)@(S*basis(S)))
def factors_for(z,y,x,kind):
    if kind=='fixed':return x['z'],x['u']
    if kind=='linear':return linear_outputs(y,z['coef'])
    return infer(x,z)
def test_file(i,sensor,setting):
    return SCORES/f'{i:02d}_{sensor}_{setting}.npz'
def ref_file(i,setting):
    return SCORES/f'ep_{i:02d}_{setting}.npz'
