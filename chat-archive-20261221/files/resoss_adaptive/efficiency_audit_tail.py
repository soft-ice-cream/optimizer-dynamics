"""Blind terminal innovations in the bounded two-mode simulation.

Read-only inputs. Never overwrites the original studies. The two final clock
prior terms can be removed without integrating the force-control remainder.
Zeroing both process noises at the two blind steps also integrates the latter.
"""
from common import save, np
from period_core import draws, S, TAU, quadrature
from period_tangent_bound import resonant_speed
from period_flow_fast_bounded import parts
from period_shift import mask

def zero_tail(data):
    """Leave all observations unchanged. Return new copies only for modified arrays."""
    if S != 32:
        raise ValueError("This audit uses a specific 16-of-32 observation rule.")
    out = list(data)
    shared = mask(data)
    for k in (7, 8):
        out[k] = data[k].copy()
        out[k][:,-1,:,-2:] = 0.
    if not np.array_equal(mask(out), shared):
        raise ValueError("Pathological clock input changed sharing under tail truncation.")
    return tuple(out)

def integrated(data, m, theta, tau=TAU):
    """Conditional expectation of the **force-clock score** over the blind steps.

    Curves, teacher gates and smoothing must use only Y and static nuisance.
    Do not transfer this shortcut to arbitrary nonlinear functions of the score.
    """
    u = zero_tail(data)
    y, _, heat, coeff, _ = parts(u, m, theta, tau)
    v = resonant_speed(u, m, y, tau)
    return y, heat + (coeff*v).sum(axis=(1,2))

def stages(data, m, theta):
    y, raw, heat, coeff, _ = parts(data, m, theta)
    v = resonant_speed(data,m,y)
    prior = (data[8][:,-1,:,-2:].sum(-1)*v[:,-1]).copy()
    prior[mask(data),1] = 0.
    full = heat + (coeff*v).sum(axis=(1,2))
    return y, raw, full, full-prior.sum(1), prior.sum(1)

def checks():
    from itertools import product
    from posterior_gate import coupling
    from efficiency_data import simulate
    from period_tangent_resonant import labels
    rows=[]
    for m in (1,2,3):
        assert (quadrature(m)[:,:,-1]==0.).all()
        n=256
        raw_data=draws(n,12,m,1960000000+m)
        z=np.random.default_rng(1960000100+m).standard_normal(n)
        t,j=coupling(z)
        for stress in (0,1):
            d=tuple(v.copy() for v in raw_data)
            if stress:
                # Only for algebraic testing outside the ordinary initial support.
                d[0][:] = [4.3,4.1]
                d[1][:] = [-.8,.4]
                t,j = .2*t,np.ones_like(t)
            first,raw,full,trim,prior=stages(d,m,t)
            y0,best=integrated(d,m,t)
            yref,ref,_=labels(zero_tail(d),m,t)
            data0,x=simulate(d,m,t,'extra',j)
            flip=tuple(a.copy()for a in d)
            flip[8][:,-1,:,-2:]*=-1.
            data1,y=simulate(flip,m,t,'extra',j)
            err0=max(np.max(abs(first-v)) for v in (data0,data1,y0,yref))
            err1=np.max(abs(trim-x['force_clock']/j))
            err2=np.max(abs(best-ref['force_clock']))
            c0=np.max(abs((x['force_clock']-y['force_clock'])/j))
            c1=np.max(abs(x['label_local']-y['label_local']))
            zero=zero_tail(d)
            data2,h2=simulate(zero,m,t,'extra',j)
            # Blind thermal sign pair per time and full blind clock pair.
            # Conditional sign average is exact by the time-triangular form.
            a=[];b=[];c=[];err3=0.
            for a30,a31,ac in product((-1.,1.),repeat=3):
                f=tuple(v.copy()for v in d)
                f[7][:,-1,:,-2] *= a30
                f[7][:,-1,:,-1] *= a31
                f[8][:,-1,:,-2:] *= ac
                yp,hs=simulate(f,m,t,'extra',j)
                err3=max(err3,np.max(abs(yp-first)))
                a.append(hs['noproj']/j)
                b.append(hs['force_clock']/j)
                c.append(hs['label_untrimmed'])
            err4=np.max(abs(np.mean(a,0)-best))
            err5=np.max(abs(np.mean(b,0)-best))
            err6=np.max(abs(np.mean(c,0)-h2['label_local']))
            err7=np.max(abs(data2-first))
            assert max(err0,err1,err2,err3,err4,err5,err6,err7)<1.e-8
            assert c0>1.e-7 and c1>1.e-7
            assert set(mask(d))=={True,False}
            row=dict(m=m,stress=stress,n=n,shared=mask(d).sum(),
                  Y=err0,formal_score=err1,dense_zero=err2,signY=err3,
                  signfull=err4,signtrim=err5,signlabel=err6,
                  prior_rms=np.mean(prior**2)**.5,remain_rms=np.mean((trim-best)**2)**.5,
                  remain_moment_rms=np.mean((x['label_local'][:,:2]-h2['label_local'][:,:2])**2)**.5,
                  flip_fc=c0,flip_label=c1)
            rows.append(row)
            print(m,stress,'max error',max(err0,err1,err2,err3,err4,err5,err6),
                  'flip',c0,c1,'RMS',row['remain_rms'],flush=True)
    save('efficiency_audit_tail',rows)

if __name__=='__main__':
    checks()
