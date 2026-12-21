"""Retrospective density domination for the finite, saturated heat simulator.

A deterministic visible-input constant. Only the final finite-difference
diagnostic evaluates a trajectory, using artificial nonrandom kicks. No WXYZ
data. This bound is intended to establish existence and order, not tightness.
"""
from common import np, ROOT, save, table
from gateaudit_tv import GUARD, CONST_NORMAL, OLD, GRIDS
from coframe_system import physical, stack, unstack, S
from scipy.special import ndtr
from math import pi, sqrt
from dataclasses import replace


def parameters(d):
    n = d.K*S
    g,b = d.factors
    assert n>=4 and (g>0.).all() and (g<=1.).all() and (b>0.).all()
    beta = (2.*pi/S)*d.freq+np.array([0.,d.h*d.detune])
    return n,g,b,beta,d.freq*d.nu*sqrt(d.h)


def clock_cap(d):
    n,g,b,beta,sigma = parameters(d)
    if d.nu==0.:
        assert abs(np.sin(beta)).min()>0.
        return 1./abs(np.prod(np.sin(beta)))
    # Bound the density modulo pi near sine zeros. The split threshold u
    # is half the smaller deterministic sine magnitude, if positive.
    u = .5*abs(np.sin(beta)).min()
    gap = np.maximum(0.,np.arcsin(abs(np.sin(beta)))-np.arcsin(u))
    def constant(x):
        cap = 2.*(np.exp(-.5*(x/sigma)**2)/(sigma*sqrt(2.*pi))+ndtr(-x/sigma)/pi)
        return pi*sum(cap)
    c = constant(0.)
    if u>0.:
        c = min(c,max(1./u,constant(gap)))
    return (n-1.)/(n-3.)*c*c


def dominance(z,t,d):
    n,g,b,beta,sigma = parameters(d)
    h = np.linalg.norm(z,axis=1)+d.tau*5.**d.m*np.linalg.norm(t*np.array([d.m,1.]),axis=1)/sqrt(2.)
    trace = .5*(n-2)*sum(b*b)
    moment = (1.+b.max()**2+.25*(h+105.**.125*sqrt(trace))**2)**4
    return (4.*CONST_NORMAL*clock_cap(d)/(GUARD*np.prod(b)**2*np.prod(g)**(n-2)))*moment


def finite_difference(z,t,d,force_degenerate):
    n,g,b,beta,sigma = parameters(d)
    e = .45*np.sin(1.27*np.arange(2*n)+.7).reshape(n,2)
    c = 1.6*np.cos(.38*np.arange(n)-1.3)
    if force_degenerate and d.nu>0.:
        # Deliberately make the penultimate rotation singular for oscillator 1.
        c[-2] = -beta[0]/sigma[0]
    area = abs(np.prod(np.sin(beta+sigma*c[:-1,None]),axis=1))
    j = int(np.argmax(area))
    analytic = .25*np.prod(b)**2*area[j]*np.prod(g)**(n-2-j)
    target = e.reshape(-1).copy()
    step = 1.e-4
    dx = np.eye(2*n)[2*j:2*j+4]
    kicks = (target[None,:]+step*np.vstack((dx,-dx))).reshape(8,d.K,S,2).transpose(0,1,3,2).copy()
    clocks = np.repeat(c[None,:],8,axis=0).reshape(8,d.K,S)
    y = stack(physical(np.repeat(z,8,axis=0),np.repeat(t,8,axis=0),kicks,clocks,d,False)['end'])
    numeric = abs(np.linalg.det((y[:4]-y[4:])/(2.*step)))
    rel = abs(numeric/analytic-1.)
    assert rel<1.e-5 and numeric>0.
    return dict(n=n,j=j,area=area[j],last_area=area[-1],predicted=analytic,
                measured=numeric,relative=rel,clock_cap=clock_cap(d))


def main():
    from gate_curve import DESIGN
    values = {(r['group'],int(r['index']),int(r['m'])):r for r in table('gateaudit_tv_fields')}
    rows = []
    check = []
    for k in OLD:
        d = DESIGN[k]
        with np.load(ROOT/'curve_teacher_training'/f'{k}_00.npz',allow_pickle=False) as u:
            x = u['X'][:24]
        z,t = unstack(x[:,12:16]),x[:,16:18]
        limit = dominance(z,t,d)
        for case in ('ordinary','singular','zero'):
            cfg = replace(d,nu=0.) if case=='zero' else d
            check.append(dict(group=k,case=case,**finite_difference(z[:1],t[:1],cfg,case=='singular')))
        for i in range(len(x)):
            for m in GRIDS:
                src = values[k,i,m]
                a = .5*float(src['log_ratio'])
                cr = a/(-np.expm1(-a))
                first = limit[i]*float(src['reference_abs'])
                second = sqrt(8.*limit[i]*float(src['h2']))*cr
                rows.append(dict(group=k,index=i,m=m,limit=limit[i],via_mean=first,via_square=second,
                                 smaller=min(first,second)))
    save('gateaudit_tv_actual',rows)
    save('gateaudit_tv_determinant',check)
    subset = [r for r in rows if r['m']==21]
    print('max relative determinant error',max(r['relative']for r in check))
    for key in ('limit','via_mean','via_square','smaller'):
        arr = [r[key] for r in subset]
        print(key,min(arr),np.median(arr),max(arr))


if __name__=='__main__':
    main()

