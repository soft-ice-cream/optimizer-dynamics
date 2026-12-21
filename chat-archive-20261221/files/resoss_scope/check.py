"""Read-only numerical audit of the archived dual-sensor and NSynth results.

Run python resoss_scope/check.py --raw to replay the geometry of the saved waves.
No training or new trajectory generation. The default checks only archived scores.
"""
from pathlib import Path
import os
for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v] = '1'
import sys, json, csv, argparse
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
DUAL = ROOT/'resoss_dual'
sys.path.insert(0, str(DUAL))
from simulate import oscillator

def table(f):
    with f.open(encoding='utf8',newline='') as h:
        return list(csv.DictReader(h))

def near(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)

def scores(domain):
    data = DUAL/'results'
    scales = json.loads((data/'scales.json').read_text())
    frozen = json.loads((data/'frozen.json').read_text())
    assert frozen['difference']=={'threshold':.375,'gain':.4}
    assert scales['difference']==1
    reported = {r['name']:r for r in table(data/'summary.csv') if int(r['domain'])==domain}
    out = {}
    with np.load(data/f'test{domain}.npz') as p:
        base = p['base']
        assert len(base)==49152
        for name in ('one273','repeat273','second273','difference','two273'):
            g = scales[name]
            a,b = p[name][:,:2].T
            delta = g*(g*a-2*b)
            active = a>0
            xx = delta[active]
            q = np.quantile(xx,.99,method='inverted_cdf')
            res = dict(gain_pct=float(-100*delta.mean()/base.mean()),
                       effective=float((delta<0).mean()),
                       mse=float((base+delta).mean()),wrong=float((xx>0).mean()),
                       cvar=float(q+100*np.maximum(xx-q,0).mean()))
            for k,v in res.items():near(v,float(reported[name][k]))
            out[name]=res
        cut=p['cut']
        a,b=p['difference'][:,:2].T
        out['cuts']=[float(100*(2*b-a)[m].mean()/base[m].mean()) for m in
                     (cut==0,(cut>0)&(cut<48),(cut>=48)&(cut<96),cut==96)]
        out['gain_ratio']=out['difference']['gain_pct']/out['two273']['gain_pct']
    return out

def replay(i):
    """Numerical checks of the identities in the audit. Hidden data never enter a fitted policy."""
    from model import anchor, direction, threshold_times
    with np.load(DUAL/'work'/f'test{i}.npz') as obs, \
         np.load(DUAL/'work'/f'truth_test{i}.npz') as old, \
         np.load(DUAL/'results'/f'test{i}.npz') as ref:
        a,pre,p,w,y = (obs[key] for key in ('a','pre','pos','w','y'))
        z,r,mirror,par = (old[key] for key in ('z','clean','mirror','par'))
        np.testing.assert_array_equal(old['cut'],ref['cut'])
        np.testing.assert_array_equal(mirror,ref['mirror'])
        np.testing.assert_array_equal(p,ref['pos'])
        S=np.where(mirror,-1.,1.)
        v=(S*p)[:,None]
        na=a[:,96:]-z-v*r
        nw=w-.6*z-.8*r
        # Re-express the stored predictor with all dependence on the first mode removed.
        projected=(1-.75*v)*r+(nw-.6*na)/.8
        diff=(w-.6*a[:,96:])/.8
        near(projected,diff)
        gerr=float(np.max(abs(projected-diff)))
        # The fixed readout, fitted only on histories, uses no gap data for b.
        # Match the block length used in the existing cache.
        b=np.vstack([anchor(a[j:j+128],pre[j:j+128],p[j:j+128]) for j in range(0,len(p),128)])
        near(b,anchor(np.column_stack([a[:,:96],np.zeros_like(y)]),pre,p))
        u=projected-b
        t=threshold_times(u,.375)
        d=direction(b,u,t,.4)
        delta=((b+d-y)**2-(b-y)**2).mean(axis=1)
        va,vb,vt,vc,vp=ref['difference'].T
        d0=direction(b,diff-b,threshold_times(diff-b,.375),.4)
        near((d0*d0).mean(1),va)
        near((d0*(y-b)).mean(1),vb)
        near(((y-b)**2).mean(1),ref['base'])
        near(t,vt)
        # After the norm cap is exhausted a round-off of 1e-16 in the remaining
        # budget can permit an additional step of size sqrt(1e-16).
        np.testing.assert_allclose(delta,va-2*vb,rtol=0,atol=1e-8)
        np.testing.assert_array_equal(delta>0,va-2*vb>0)
        # Check the block identities of the exact discrete-time Gaussian transition.
        J=np.diag([-1.,1.,-1.,1.])
        cov_error=0.
        for par_j in par[::384]:
            F,_,L,R=oscillator(par_j,i==1)
            near(F@J,J@F)
            err=J@(L@L.T)@J-R@R.T
            near(err,0.)
            cov_error=max(cov_error,float(abs(err).max()))
        audit=paths(i,ref,b,y,r)
        return dict(n=len(t),n_parameters=len(par[::384]),max_difference_error=gerr,
                    max_delta_error=float(abs(delta-(va-2*vb)).max()),
                    max_cov_error=cov_error,prefix=audit)

def paths(i,ref,b,y,r):
    """Contrast the calibrated terminal event with a path event, with frozen predictions."""
    from model import direction,threshold_times,scales,settings
    name='two273'
    with np.load(DUAL/'work'/f'obs_test{i}_{name}.npz') as obs:
        u=obs['u']
    c=settings()[name]
    g=scales()[name]
    t=threshold_times(u,c['threshold'])
    d=direction(b,u,t,c['gain'])
    a,v,start,vc,pts=ref[name].T
    near(t,start)
    assert np.all(a>0) and np.all(t<96)
    near((d*d).mean(1),a)
    near((d!=0).sum(1),pts)
    res={}
    for tag,target,inner in [('measured',y,v),('clean',r,vc)]:
        near((d*(target-b)).mean(1),inner)
        diff=((b+g*d-target)**2-(b-target)**2)
        prefix=diff.cumsum(axis=1)/np.arange(1,97)
        near(prefix[:,-1],g*(g*a-2*inner))
        hit=prefix>0
        ever=hit.any(1)
        direct=((g*d)*(g*d+2*(b-target))).cumsum(1)
        np.testing.assert_array_equal(ever,(direct>0).any(1))
        # Descriptive sensitivity to magnitude, duration, and when one reads the output.
        # No threshold here changes the original deployed or calibration rule.
        duration=np.zeros(len(t),int)
        longest=duration.copy()
        for col in hit.T:
            duration=(duration+1)*col
            longest=np.maximum(longest,duration)
        peak=prefix.max(1)
        total_peak=direct.max(1)/96
        ix=np.arange(96)
        last=np.max(np.where(hit,ix[None,:]+1,0),axis=1)
        assert np.array_equal(ever,longest>0) and np.array_equal(ever,last>0)
        def quantiles(z):
            return np.quantile(z[ever],[.5,.9,.99],method='inverted_cdf').tolist()
        res[tag]=dict(n=len(b),ever=int(ever.sum()),ever_rate=float(ever.mean()),
              terminal=int(hit[:,-1].sum()),recovered=int((ever&(~hit[:,-1])).sum()),
              first_update_positive=int(hit[np.arange(len(t)),t].sum()),
              ever_from_8th=int(hit[:,7:].any(1).sum()),ever_from_32nd=int(hit[:,31:].any(1).sum()),
              longest_consecutive_if_hit=quantiles(longest),last_positive_if_hit=quantiles(last),
              longest_ge8=int((longest>=8).sum()),longest_ge32=int((longest>=32).sum()),
              peak_mean_if_hit=quantiles(peak),peak_partial_sum_over_96_if_hit=quantiles(total_peak),
              peak_mean_over_001=int((peak>.01).sum()),peak_mean_over_01=int((peak>.10).sum()),
              peak_partial_sum_over_96_gt_001=int((total_peak>.01).sum()),
              peak_partial_sum_over_96_gt_01=int((total_peak>.10).sum()),
              positive_at_k={str(k):int(hit[:,k-1].sum()) for k in [1,8,16,32,64,96]})
    return res

def acoustic():
    """Reuse all pre-existing per-note errors. No new fitting or tuning."""
    path=ROOT/'resoss_v3'/'real'
    rows=table(path/'by_note.csv')
    assert len(rows)==411*4
    avg={}
    for row in rows:
        k=(row['instrument'],row['note'])
        if k not in avg:avg[k]=[float(row['coherence']),{}]
        c,loss=avg[k]
        near(c,float(row['coherence']))
        assert row['gap_ms'] not in loss
        loss[row['gap_ms']]=[float(row[z]) for z in ('own','paired')]
    assert all(set(v[1])=={'64','128','256','512'} for v in avg.values())
    ids=np.array([k[0] for k in avg])
    good=np.array([v[0]>=.8 for v in avg.values()])
    mse=np.array([np.mean(list(v[1].values()),axis=0) for v in avg.values()])
    out={}
    for key,mask in [('all',np.ones(len(good),bool)),('high',good),('low',~good)]:
        mean=np.array([mse[(ids==s)&mask].mean(0) for s in np.unique(ids[mask])])
        out[key]=dict(n=int(mask.sum()),ids=len(mean),
                      reduction_pct=float(100*(1-mean[:,1].mean()/mean[:,0].mean())))
        old=json.loads((path/'screen.json').read_text())
        expected=(old['pooled'] if key=='all' else old['coherence'][key])
        near(out[key]['reduction_pct'],expected['comparisons']['paired_over_own']['reduction_pct'])
    # Compare the two strata within the very same instruments. Descriptive only.
    common=sorted(set(ids[good])&set(ids[~good]))
    benefit=mse[:,0]-mse[:,1]
    paired=np.array([[benefit[(ids==s)&mask].mean() for mask in (good,~good)] for s in common])
    dd=paired[:,0]-paired[:,1]
    sample=np.random.default_rng(20261218).integers(len(dd),size=(20000,len(dd)))
    out['shared_ids']=dict(n=len(dd),notes_high=int(sum(np.isin(ids,common)&good)),
        notes_low=int(sum(np.isin(ids,common)&~good)),mean_gain_high_low=paired.mean(0).tolist(),
        high_better=int((dd>0).sum()),contrast=float(dd.mean()),
        descriptive_interval=np.quantile(dd[sample].mean(1),[.025,.975]).tolist())
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',action='store_true')
    args=parser.parse_args()
    results={'dual':[scores(i) for i in [0,1]],'acoustic':acoustic()}
    if args.raw:results['replay']=[replay(i) for i in [0,1]]
    print(json.dumps(results,indent=2,allow_nan=False))
