"""Offline audit of the ideal-reference node experiment; no raw work directory needed."""
from node import (HERE, H, PRIMARY, NAMES, bootstrap, check, digest, direction, csv, json, np)
from scipy.stats import norm, binom
from scipy.integrate import quad
import argparse

def read(key):
    with (HERE/f'{key}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def compare(x,y,atol=1.e-10):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=1.e-9,atol=atol,equal_nan=True)

def check_calibration(scales,quick=False):
    k=4.2
    sigma=np.sqrt(1+(.12*1.9)**2)
    rem0=quad(lambda z:(z*z-k*k)*norm.pdf(z,scale=sigma),k,np.inf,epsabs=1.e-14)[0]/k
    steps=read('steps')
    cal=[dict(np.load(HERE/f'cal{i}.npz')) for i in range(2)]
    for m in NAMES[1:]:
        gmax=int(round(scales[m]*1000))
        stop=min(gmax+1,1000)
        rr=[r for r in steps if r['method']==m]
        assert len(rr)==2*stop
        for j in range(1,stop+1):
            q=rr[2*j-2:2*j]
            assert [int(r['domain']) for r in q]==[0,1]
            assert all(float(r['gamma'])==j/1000 for r in q)
            assert all(r['accepted']=='True' for r in q)==(j<=gmax)
            if quick and j not in {1,gmax,stop}:continue
            for i,r in enumerate(q):
                g=j/1000
                a,b=cal[i][m].T
                assert len(a)==65536 and (a>0).all() and (a<=.25+1e-9).all()
                x=g*(g*a-2*b)
                wrong=int(np.count_nonzero(x>0))
                prob=binom.cdf(wrong,len(x),.05)
                L=max(0.,4.6*g-.02)
                W=np.minimum(np.maximum(x-.02,0.),L)+g*rem0-.0008
                loge=np.log1p(-.95*W/max(.0008,L+g*rem0)).sum()
                assert int(r['n'])==len(x) and int(r['errors'])==wrong
                compare(r['p'],prob)
                compare(r['log_e'],loge)
                assert (prob<=.0125)==(r['pass_freq']=='True')
                assert (loge>=np.log(80.))==(r['pass_tail']=='True')
                assert (prob<=.0125 and loge>=np.log(80.))==(r['accepted']=='True')
    print('PASS',len(steps),'ordered calibration rows,', 'boundary' if quick else 'all', 'p-values and tail tests')

def samples(i,scales,p):
    s=dict(np.load(HERE/f'samples{i}.npz'))
    a,b,w,dup,y,clean=(s[k] for k in ('a','b','w','dup','y','clean'))
    n=len(a)
    assert n==32
    compare(p['cut'][:n],s['cut'])
    compare(p['base'][:n],((y-b)**2).mean(1))
    compare(p['clean_base'][:n],((clean-b)**2).mean(1))
    compare(p['direct'][:n],(((w-.6*a)/.8-y)**2).mean(1))
    for m in NAMES[1:]:
        second=dup if m=='repeat' else (None if m=='single' else w)
        d=direction(m,b,a,second)
        assert np.max((d*d).mean(1))<=.25+1.e-10
        assert np.max(np.maximum(d*(2*b+d),0.).mean(1))<=.40+1.e-10
        for t in range(1,H):
            v=direction(m,b[:,:t],a[:,:t],None if second is None else second[:,:t])
            compare(v,d[:,:t],0.)
        A,B,C,N=p[m][:n].T
        compare(A,(d*d).mean(1))
        compare(N,np.count_nonzero(d,axis=1))
        for g in (1.,scales[m]):
            for truth,B0 in [(y,B),(clean,C)]:
                inc=((truth-b-g*d)**2-(truth-b)**2).mean(1)
                compare(inc,g*g*A-2*g*B0)

def check_test(scales,quick):
    rows=read('summary')+read('by_cut')
    assert len(rows)==2*2*6*len(NAMES)
    for i in (0,1):
        p=dict(np.load(HERE/f'test{i}.npz'))
        samples(i,scales,p)
        cut=p['cut']
        n=len(cut)
        assert n==24576
        masks=dict(now=cut==0,early=(cut>0)&(cut<48),late=(cut>=48)&(cut<H),never=cut==H,
                   endpoints=(cut==0)|(cut==H),all=np.ones(n,bool))
        for r in rows:
            if int(r['domain'])!=i:continue
            m=r['method'];g=scales[m] if r['stage']=='cal' else float(m!='none')
            compare(r['gamma'],g)
            sel=masks[r['condition']]
            base=p['base'][sel]
            if m=='none':a=b=c=pts=np.zeros(len(base))
            else:a,b,c,pts=p[m][sel].T
            compare(r['n'],len(a))
            x=g*g*a-2*g*b
            use=(a>0)&(g>0)
            compare(r['direction_wrong_n'],((a>0)&(b<=0)).sum())
            compare(r['active'],use.sum())
            compare(r['wrong_n'],(x>0).sum())
            compare(r['effective_n'],(x<0).sum())
            compare(r['effective'],(x<0).mean())
            compare(r['material'],(x<=-.01).mean())
            compare(r['mse'],(base+x).mean())
            compare(r['clean_mse'],(p['clean_base'][sel]+g*g*a-2*g*c).mean())
            compare(r['gain_pct'],-100*x.sum()/base.sum())
            compare(r['point_fraction'],pts[use].sum()/(H*len(pts)))
            compare(r['mean_energy'],g*g*a.mean())
            if use.any():
                q=np.quantile(x[use],.99,method='inverted_cdf')
                compare(r['cvar99'],q+100*np.maximum(x[use]-q,0.).mean())
                compare(r['wrong'],(x[use]>0).mean())
            else:assert np.isnan(float(r['cvar99'])) and np.isnan(float(r['wrong']))
        if not quick:
            ci=bootstrap(i,p,scales[PRIMARY])
            saved=[r for r in read('intervals') if int(r['domain'])==i]
            assert len(ci)==len(saved)
            for r,ref in zip(ci,saved):
                assert r['metric']==ref['metric']
                compare(r['hi'],ref['hi'])
                compare(r['lo'],ref['lo'])
    print('PASS node samples, 95 prefix lengths, budgets, grouped risks, weighted CVaR')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--quick',action='store_true')
    quick=ap.parse_args().quick
    check()
    release=json.loads((HERE/'decision.json').read_text())
    assert release['step_hash']==digest(HERE/'steps.csv') and release['freeze']==digest(HERE/'frozen.json')
    check_calibration(release['scales'],quick)
    check_test(release['scales'],quick)
