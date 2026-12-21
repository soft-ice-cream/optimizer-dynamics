"""Read-only imports of both preceding releases. This experiment owns its outputs."""
from pathlib import Path
import os,sys,time,csv,json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'resoss_budget'
sys.path.insert(0,str(OLD))
import network as net
import levels
from levels import np
from scipy.stats import t as student
ROOT=HERE/'results'
ROOT.mkdir(exist_ok=True)
def save(name,rows):
    out=ROOT/(name+'.csv')
    with out.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def table(name):
    with (ROOT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def record(name,data):
    (ROOT/(name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a)),encoding='utf8')
def read(name):return json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))
def ci(x):
    x=np.array(x)
    t=student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return np.array([x.mean(),x.mean()-t,x.mean()+t])
def inner(x,y):return np.einsum('...i,...i->...',x,y)
def u2(d):
    # Off-diagonal inner product average. Does not clip the estimate.
    n=len(d)
    return (inner(d.sum(0),d.sum(0))-inner(d,d).sum())/(n*(n-1))
def paired(n,seed,eps,stress,method='avg',high='step',individual=False):
    (x,y),(a,b)=levels.sample(n,seed,stress,high,method,eps)
    return net.gradient((x,y),individual),net.gradient((x if a is None else a,b),individual)
CASES={'std':(.06,False),'stress':(.06,True),'short':(.03,False),'long':(.12,False)}
