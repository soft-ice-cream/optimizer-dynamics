"""A locked modal-node experiment. File order: python node.py freeze, cal, test."""
from pathlib import Path
import os, csv, sys, json, hashlib
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from predict import limited
from calibrate import step

N = H = 96
PRIMARY = 'mixed'
NAMES = ('none','single','repeat','mixed','half')
SIZES = {'nodecal':65536,'nodetest':24576}
def direction(name,b,a,extra=None):
    if name=='none':return np.zeros_like(b)
    if name=='single':
        proposal=.10*np.tanh(a)
    elif name=='repeat':
        proposal=.10*np.tanh(.5*(a+extra))
    elif name in ('mixed','half'):
        gain=1. if name=='mixed' else .5
        proposal=gain*((extra-.6*a)/.8-b)
    else:raise ValueError(name)
    return limited(b,proposal)

def csv_write(name,rows):
    with (HERE/f'{name}.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def digest(filename):
    return hashlib.sha256(filename.read_bytes()).hexdigest()

def hashes():
    files=[HERE/'node.py',HERE/'protocol.md',ROOT/'predict.py',ROOT/'calibrate.py',
           ROOT/'simulate.py',ROOT/'make_data.py']
    return dict(names=list(NAMES),primary=PRIMARY,
                sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files})

def check():
    if json.loads((HERE/'frozen.json').read_text())!=hashes():raise ValueError('locked source changed')
def collect(stage,i):
    check()
    assert stage in SIZES
    if stage=='nodetest':
        stamp=json.loads((HERE/'decision.json').read_text())
        assert stamp['freeze']==digest(HERE/'frozen.json')
    # Load only B*, a and an extra sensor. The second call opens target labels, once directions exist.
    f=ROOT/'work'/f'{stage}{i}.npz'
    t=ROOT/'work'/f'truth_{stage}{i}.npz'
    with np.load(t) as z:b=z['bstar']
    with np.load(f) as z:
        assert np.count_nonzero(z['pos'])==0
        a=z['a'][:,N:]
        w=z['w']
        dup=z['dup']
    assert a.shape==w.shape==dup.shape==b.shape==(SIZES[stage],H)
    parts={m:[] for m in NAMES[1:]}
    for k in range(0,len(a),2048):
        sl=slice(k,k+2048)
        for m in NAMES[1:]:
            extra=dup[sl] if m=='repeat' else (None if m=='single' else w[sl])
            d=direction(m,b[sl],a[sl],extra)
            assert np.max(np.mean(d*d,1))<=.25+1.e-10
            assert np.max(np.mean(np.maximum(d*(2*b[sl]+d),0.),1))<=.4+1.e-10
            parts[m].append(d)
    with np.load(f) as z:y=z['y']
    test=stage=='nodetest'
    if test:
        with np.load(t) as z:clean,cut=z['clean'],z['cut']
        observed=(w-.6*a)/.8
        pack=dict(cut=cut,base=np.mean((b-y)**2,1),clean_base=np.mean((b-clean)**2,1),
                  direct=np.mean((observed-y)**2,1))
        # First records in index order. No selection by outcome.
        np.savez_compressed(HERE/f'samples{i}.npz',a=a[:32],b=b[:32],w=w[:32],
                            dup=dup[:32],y=y[:32],clean=clean[:32],cut=cut[:32])
    else:pack={}
    for m in NAMES[1:]:
        d=np.concatenate(parts.pop(m))
        A=(d*d).mean(1)
        B=(d*(y-b)).mean(1)
        assert np.isfinite(B).all() and (A>0).all()
        vals=[A,B]
        if test:vals.extend([(d*(clean-b)).mean(1),np.sum(d!=0.,1)])
        pack[m]=np.column_stack(vals)
    np.savez_compressed(HERE/f'{"test" if test else "cal"}{i}.npz',**pack)
    print('stored',stage,i,len(a),flush=True)

def calibrate():
    check()
    cal=[dict(np.load(HERE/f'cal{i}.npz')) for i in (0,1)]
    rows=[];scales={'none':0.}
    for m in NAMES[1:]:
        scales[m]=0.
        for k in range(1,1001):
            checks=[dict(method=m,domain=i,**step(k/1000,cal[i][m])) for i in (0,1)]
            rows.extend(checks)
            if not all(r['accepted'] for r in checks):break
            scales[m]=k/1000
    return scales,rows

def cvar(x):
    if not x.size:return np.nan
    y=np.sort(x)[::-1]
    k,r=divmod(len(x),100)
    return (100*y[:k].sum()+r*y[k])/len(x)

def summary(i,m,g,mode,condition,p,mask):
    v=p[m][mask] if m!='none' else np.zeros((mask.sum(),4))
    a,b,bc,points=v.T
    x=g*(g*a-2*b)
    base=p['base'][mask]
    clean_base=p['clean_base'][mask]
    raw=a>0
    use=raw&(g>0)
    xx=x[use]
    n=len(a)
    k=int((x>0).sum())
    lo,hi=binomtest(k,len(xx)).proportion_ci(confidence_level=.95,method='exact') if len(xx) else (np.nan,np.nan)
    return dict(domain=i,method=m,stage=mode,condition=condition,gamma=g,n=n,active=len(xx),rate=use.mean(),
                direction_wrong_n=(b[raw]<=0).sum(),direction_floor=(b[raw]<=0).mean() if raw.any() else np.nan,
                wrong_n=k,wrong=k/len(xx) if len(xx) else np.nan,wrong_lo=lo,wrong_hi=hi,
                cvar99=cvar(xx),effective_n=(x<0).sum(),effective=(x<0).mean(),material=(x<=-.01).mean(),
                mse_base=base.mean(),mse=(base+x).mean(),gain_pct=-100*x.mean()/base.mean(),
                clean_mse=(clean_base+g*(g*a-2*bc)).mean(),clean_baseline=clean_base.mean(),
                point_fraction=points.sum()/(n*H) if g else 0.,mean_energy=g*g*a.mean(),
                direct_no_limits_mse=p['direct'][mask].mean())

def bootstrap(i,p,g,reps=2000):
    rng=np.random.default_rng(208095+i)
    a,b=p[PRIMARY][:,:2].T
    x=g*(g*a-2*b)
    n=len(x)
    assert (a>0).all()
    k,r=divmod(n,100)
    vals=[]
    for j in range(0,reps,32):
        ids=rng.integers(n,size=(min(32,reps-j),n))
        y=x[ids]
        base=p['base'][ids].mean(1)
        s=np.partition(-y,k,axis=1)
        tail=-(100*s[:,:k].sum(1)+r*s[:,k])/n
        vals.append(np.column_stack([y.mean(1),-100*y.mean(1)/base,(y<0).mean(1),
                                     (y<=-.01).mean(1),tail]))
    out=np.vstack(vals)
    ci=np.quantile(out,[.025,.975],axis=0).T
    if not g:ci[-1]=np.nan
    return [dict(domain=i,name=PRIMARY,reps=reps,seed=208095+i,metric=key,lo=lo,hi=hi)
            for key,(lo,hi) in zip(['mse_difference','gain_pct','effective','material','cvar99'],ci)]

def report():
    check()
    s=json.loads((HERE/'decision.json').read_text())['scales']
    rows=[];groups=[];intervals=[]
    for i in (0,1):
        p=dict(np.load(HERE/f'test{i}.npz'))
        cuts=p['cut']
        for m in NAMES:
            for mode,g in [('raw',float(m!='none')),('cal',s[m])]:
                r=summary(i,m,g,mode,'all',p,np.ones(len(cuts),bool))
                rows.append(r)
                print(i,m,mode,g,r['active'],r['wrong_n'],*(round(r[k],6) for k in 
                      ['direction_floor','wrong','cvar99','effective','material','mse_base','mse','gain_pct']),flush=True)
                for label,mask in [('now',cuts==0),('early',(cuts>0)&(cuts<48)),('late',(cuts>=48)&(cuts<H)),
                                   ('never',cuts==H),('endpoints',(cuts==0)|(cuts==H))]:
                    groups.append(summary(i,m,g,mode,label,p,mask))
        intervals.extend(bootstrap(i,p,s[PRIMARY]))
    csv_write('summary',rows)
    csv_write('by_cut',groups)
    csv_write('intervals',intervals)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':
        (HERE/'frozen.json').write_text(json.dumps(hashes(),indent=2))
        check()
        print('frozen',NAMES,PRIMARY)
    elif mode=='cal':
        for i in (0,1):collect('nodecal',i)
        s,steps=calibrate()
        csv_write('steps',steps)
        (HERE/'decision.json').write_text(json.dumps(dict(freeze=digest(HERE/'frozen.json'),
                    scales=s,step_hash=digest(HERE/'steps.csv')),indent=2))
        print('calibration complete',s)
    elif mode=='test':
        for i in (0,1):collect('nodetest',i)
        report()
    elif mode=='score':report()
    else:raise ValueError('freeze | cal | test | score')
