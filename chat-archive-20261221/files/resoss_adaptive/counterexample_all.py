"""Compare the full tangent and clock-corrected labels to a common slow martingale."""
from common import *
from period_core import S,draws,TAU
from period_shift import starts
from period_tangent_resonant_check import leading
from period_tangent_bound import generate,resonant_speed
from period_flow_fast_bounded import parts
from period_bounded import simulate
from counterexample_taper import shrink
def trial(m,K,b,n=64):
    seed=1853000000+100000*m+100*K+b
    data=draws(n,K,m,seed)
    t=np.random.default_rng(seed+50000).uniform(-.8,.8,n)
    y,raw,heat,coef,peak=parts(data,m,t)
    speed=resonant_speed(data,m,y)
    correction=speed*coef
    old=heat+correction.sum((1,2))
    taper=heat+(correction*shrink(data)).sum((1,2))
    y1,all_source=generate(data,m,t,mode='all')
    y2,q,u=simulate(data,m,t)
    np.testing.assert_allclose(y,y1,atol=2.e-10,rtol=2.e-10)
    np.testing.assert_allclose(y,y2,atol=2.e-10,rtol=2.e-10)
    reconstructed=starts(data[:7]+(u,)+data[8:],m)[:,:-1]
    M,*rest=leading(data,y,reconstructed,m,t)
    def sq(a):return np.mean(a*a)
    return dict(m=m,K=K,b=b,n=n,seed=seed,slow=sq(M),old=sq(old),all_source=sq(all_source),
                taper=sq(taper),old_err=sq(old-M),all_err=sq(all_source-M),taper_err=sq(taper-M),
                paired=sq(old-all_source),change=sq(old-taper),delta=sq(taper)-sq(old),
                all_delta=sq(all_source)-sq(old))
def main():
    rows=[]
    for m in [3,1,2]:
        for K in [12,24,48,96,192]:
            a=[trial(m,K,b) for b in range(24)]
            rows+=a
            def rms(k):
                x=np.array([u[k] for u in a])
                y=np.sqrt(x.mean())
                return f'{y:.4f} ± {x.std(ddof=1)/(2.*y*np.sqrt(len(x))):.4f}'
            print(m,K,'old all taper diff',*[rms(k) for k in ['old_err','all_err','taper_err','paired']],flush=True)
            save('counterexample_all',rows)
if __name__=='__main__':main()
