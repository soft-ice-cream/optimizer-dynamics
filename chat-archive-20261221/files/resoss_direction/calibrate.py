"""Fixed-sequence test on independent simulation records, frozen policies only."""
from policy import *
from scipy.stats import binom,norm
from hashlib import sha256
from math import log,ceil
ALPHA=.0125
K=4.2
VAR=1+(.12*1.9)**2
D=.5
F=.4
T=.02
BUDGET=.01*(.10-T)
h=K/np.sqrt(VAR)
R=D/K*2*VAR*(h*norm.pdf(h)+(1-h*h)*norm.sf(h))
def lock():
    for name,q in json.loads((OUT/'lock.json').read_text()).items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=q:raise ValueError(name+' was changed')
def step(g,v):
    a,b=v[:,:2].T
    active=a>0
    n=int(active.sum())
    x=g*(g*a[active]-2*b[active])
    mistakes=int(np.sum(x>0))
    p=float(binom.cdf(mistakes,n,.05)) if n else 1.
    rem=g*R
    L=max(0.,g*(F+2*D*K)-T)
    M=max(BUDGET,L+rem)
    W=np.clip(x-T,0.,L)+rem-BUDGET
    e=float(np.log1p(-.95*W/M).sum()+(len(v)-n)*np.log1p(-.95*rem/M))
    return dict(gamma=g,n=n,errors=mistakes,p=p,log_e=e,pass_freq=p<=ALPHA,
                pass_tail=e>=log(1/ALPHA),accepted=p<=ALPHA and e>=log(1/ALPHA))
def select_gamma(verbose=True):
    lock()
    cal=[dict(np.load(OUT/f'cal{i}.npz')) for i in (0,1)]
    rows=[];samples={}
    for name,cfg in config().items():
        v=[d[name] for d in cal]
        assert all(x.shape==(65536,2) and np.isfinite(x).all() and x[:,0].max()<=.25+1.e-10 for x in v)
        if name=='legacy':
            samples[name]={'gamma':.207,'status':'previous'}
            continue
        g=0.
        for j in range(1,1+round(1000*cfg.get('cap',1.))):
            r=[dict(method=name,domain=k,**step(j/1000.,x)) for k,x in enumerate(v)]
            rows.extend(r)
            if not all(a['accepted'] for a in r):break
            g=j/1000.
        fail=[str(q['domain'])+'/'+kind for q in r for kind in ('freq','tail') if not q['pass_'+kind]]
        samples[name]=dict(gamma=g,status='pass' if g else 'no_update',stop=fail)
        if verbose:print(name,g,fail,flush=True)
    return samples,rows
if __name__=='__main__':
    s,t=select_gamma()
    (OUT/'calibrated.json').write_text(json.dumps(s,indent=2))
    write('steps',t)
