"""Offline checks with independent formulas for the saved scores and calibration."""
from data import *
from predict import reconstruct
from score import stats,NAMES,POLICIES
from severity import METHODS
from scipy.stats import binom
def readcsv(name):
    with (OUT/f'{name}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def check(a,b,atol=1e-10):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=atol)

def roots(a,r):
    # Independent bisection on [0,1], without a quadratic root formula.
    low=np.zeros(len(r));high=np.ones(len(r))
    for _ in range(54):
        g=.5*(low+high)
        ok=g*g*a-2*g*r<=TOL
        low[ok]=g[ok];high[~ok]=g[~ok]
    return low

def check_scales():
    cal=stats('cal')
    group=stats('groupcal')
    sc=json.loads((OUT/'scales.json').read_text())
    for v in readcsv('calibration'):
        key=v['method'];pol=v['policy'];r=int(v['rank'])
        d=cal if pol.endswith('global') else group
        by=pol.endswith('group')
        n=int(v['n'])
        p=float(v['limit'])
        delta=.05/(6 if by else 1)
        assert binom.cdf(r-1,n,p)<=delta<binom.cdf(r,n,p)
        z=d[key];scale=sc[key][pol]
        if by:
            pos=float(v['pos'])
            z=z[d['pos']==pos]
            scale=scale[np.searchsorted(POS,pos)]
        assert z.shape==(n,3)
        check(np.sort(roots(*z.T[:2]))[r-1],scale)
        check(float(v['scale']),scale)
    print('PASS calibration inputs, binomial ranks and independent bisection')
    return sc

def check_tables(sc):
    rows=readcsv('summary')
    sub=readcsv('subgroups')
    assert len(rows)==len(NAMES)*len(POLICIES)*4 and len(sub)==8*len(rows)
    for split in ('test','shift'):
        d=stats(split)
        scores={}
        for v in rows+sub:
            if v['split']!=split:continue
            key=v['method'];pol=v['policy']
            x=d[key]
            g=sc[key][pol]
            if isinstance(g,list):g=np.array(g)[np.searchsorted(POS,d['pos'])]
            k=1 if v['target']=='record' else 3
            dif=g**2*x[:,0]-2*g*x[:,k]
            base=x[:,k+1]
            if 'group' in v:
                mask=(d['pos']==float(v['value'])) if v['group']=='pos' else (d['mirror']==(v['value']=='True'))
                dif=dif[mask];base=base[mask]
            else:
                scores[v['target'],key+':'+pol]=base+dif
                if key=='tail273':scores[v['target'],'history:full']=base
            n=int(v['n'])
            assert n==len(dif) and int(v['count'])==int((dif>TOL+1e-12).sum())
            check((base+dif).mean(),float(v['mse']))
            check(-100*dif.mean()/base.mean(),float(v['gain']))
            check(np.sort(dif)[-int(np.ceil(.01*n)):].mean(),float(v['worst1']))
        for v in readcsv('paired'):
            if v['split']!=split:continue
            x=scores[v['target'],v['left']]
            y=scores[v['target'],v['right']]
            check(100*(1-x.mean()/y.mean()),float(v['gain']))
    print('PASS 336 main score rows, 2688 groups and paired gains')

def check_samples(sc):
    with np.load(OUT/'sample.npz') as f:d=dict(f)
    test=stats('test')
    a,h,p=d['a'],d['pre'],d['pos']
    for n in ['history','fir']+[m+str(s) for m in ('mse','tail') for s in SEEDS]:
        z=reconstruct(a,h,p,n,'full')
        check(z,d[n],5e-6)
        for t in [1,17,74]:
            check(reconstruct(a[:,:N+t],h,p,n,'full'),z[:,:t],5.e-6)
        if n=='history':continue
        for pol in ('global','group','noise_group','noise_global'):
            q=reconstruct(a,h,p,n,pol)
            g=sc[n][pol]
            if isinstance(g,list):g=np.array(g)[np.searchsorted(POS,p),None]
            check(q,d['history']+g*(d[n]-d['history']),5.e-6)
    for name in NAMES:
        z=test[name][d['ix']]
        b=d['phy_history' if name.startswith('phys_') else 'history']
        v=d[name] if name in d else d['phy_'+('history' if name=='phistory' else name.split('_')[-1])]
        for k,target in [(1,'y'),(3,'clean')]:
            y=d[target]
            for g in [0,.47,1]:
                check(((y-(b+g*(v-b)))**2).mean(1),z[:,k+1]+g*g*z[:,0]-2*g*z[:,k])
        delta=lambda y:np.mean((y-v)**2-(y-b)**2,axis=1)
        check(delta(d['y'])-delta(d['clean']),-2*np.mean((v-b)*(d['y']-d['clean']),axis=1))
    print('PASS saved predictions, causal prefixes, noise identity, measured and latent scores')

def check_extra():
    sc=json.loads((OUT/'severity_scales.json').read_text())
    for split in ['cal','altcal','test','shift']:
        with np.load(OUT/f'repeat_{split}.npz') as f:v,b=f['v'],f['base']
        if split.endswith('cal'):
            q=np.stack([np.sort(roots(*u.T)) for u in v.transpose(1,0,2)])
            if split=='cal':c=q
            else:
                for j,n in enumerate(METHODS):
                    check(sc[n]['both'],min(c[j,45],q[j,45]))
                    check(sc[n]['original'],c[j,47])
            continue
        for row in readcsv('severity'):
            if row['split']!=split:continue
            n=row['method']
            g=sc[n][row['policy']]
            z=v[:,METHODS.index(n)]
            diff=z[:,0]*g*g-2*g*z[:,1]
            check(float(row['mse']),(b+diff).mean())
            check(float(row['violation']),(diff>TOL+1.e-12).mean())
            check(float(row['worst1']),np.sort(diff)[-len(b)//100:].mean())
    assert binom.cdf(45,1200,.05)<=.025<binom.cdf(46,1200,.05)
    print('PASS independent replication, two-population ranks and tail severity')

if __name__=='__main__':
    scales=check_scales()
    check_tables(scales)
    check_samples(scales)
    check_extra()
