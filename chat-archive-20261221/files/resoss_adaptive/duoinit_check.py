"""Algebra, prior boundary, diagonal reduction, observation and gate checks."""
from common import np,save,sys
from duoinit_core import labels,initial_fields,static_law,draws,LO,HI
import duo_physics as ph
import origin
import origin_minimum as om
import origin_supervise as osup
import period_tangent_bound as pt
from efficiency_audit_tail import zero_tail
from duo_precision import gate
from duo_moments import correct

def sup(x):
    return float(np.max(abs(x)))
def divergence(data,m,tau):
    # Real Cartesian finite difference, independently differencing both gains.
    x=(data[0]-1j*data[1])/np.sqrt(2.)
    gap=np.minimum(abs(x)-LO,HI-abs(x)).min(1)
    use=gap>1.e-4
    assert use.sum()>16
    data=tuple(z[use] for z in data)
    x=x[use]
    def vf(z):
        s=(np.sqrt(2.)*z.real,-np.sqrt(2.)*z.imag)+data[2:]
        return initial_fields(s,m,tau)[0]
    def fd(h):
        out=np.zeros((len(x),2))
        for k in range(2):
            for d in (1,1j):
                eps=np.zeros_like(x)
                eps[:,k]=h*d
                out+=((vf(x+eps)-vf(x-eps))[:,k]/(2*h*d)).real
        return out
    d=initial_fields(data,m,tau)[1]
    f0=fd(2.e-5)
    f1=fd(1.e-5)
    ext=(4.*f1-f0)/3.
    bound=0.
    for k in range(2):
        for end in (LO,HI):
            e=x.copy()
            e[:,k]=x[:,k]*end/abs(x[:,k])
            n=(e[:,k]/end).conj()
            bound=max(bound,sup((vf(e)[:,k]*n[:,None]).real))
    return sup(ext-d),bound
def trial(m,i,tau):
    s=2402000000+10000*i+100*m
    n=128
    data=draws(n,12,m,s,tau)
    t=np.random.default_rng(s+1).uniform(-.8,.8,(n,2))
    scalar=np.ascontiguousarray(t[:,0])
    y,e=labels(data,m,t,tau,details=True)
    yref,f=ph.labels(data,m,t,tau,fast=True)
    tail,et=labels(zero_tail(data),m,t,tau,details=True)
    y1,e1=labels(data,m,scalar[:,None],tau,details=True)
    y2,v=om.labels(data,m,scalar,tau)
    y3,w=pt.generate(data,m,scalar,tau,'all')
    current=origin.fields(data,m,tau)
    law=static_law(data,m,y,tau)
    prior=osup.static_law(data,m,y,tau)
    B,T=gate(law,law['H'],4)
    new=correct(t,e['reduced'],B,4)
    Zd,_=gate(law,law['H'],4,scale=1.5)
    qerr=sup(correct(t,e['reduced'],Zd,4)-new)
    alt=draws(n,12,m,s+2,tau)
    replaced=(alt[0],alt[1])+data[2:]
    static=static_law(replaced,m,y,tau)
    div_err,flux=divergence(data,m,tau)
    checks=dict(y=sup(y-yref),path=sup(e['path']-f['path']),raw_energy=sup(e['energy']-f['energy']),
        peak=sup(e['peak']-f['peak']),zero_tail_y=sup(y-tail),
        zero_tail_score=max(sup(e[k]-et[k])for k in ('minimum','reduced','initial_qp','logdet')),
        diagonal_y=max(sup(y1-y2),sup(y2-y3)),reduced=sup(e1['reduced'].sum(1)-v),
        minimum=sup(e1['minimum'].sum(1)-w),velocity=sup(e['field'].sum(2)-current['v']),
        divergence=sup(e['div'].sum(1)-current['div']),law_s=sup(law['s'].sum(1)-prior[:,0]),
        law_H=sup(law['H'].sum((1,2))+prior[:,1]),M_deficit=max(0.,-np.linalg.eigvalsh(law['M']-law['H']).min()),
        x_invariance=max(sup(law[k]-static[k])for k in law),fd_div=div_err,boundary=flux,gate=qerr)
    print('m,tau',m,tau,'max',max(checks.values()),'fd',div_err,'gate',qerr,flush=True)
    assert max(checks.values())<1.e-7,checks
    return dict(m=m,tau=tau,n=n,seed=s,**checks)
def run():
    rows=[]
    for i,tau in enumerate((.0025,.03,.12,.72)):
        for m in (1,2,3):
            rows.append(trial(m,i,tau))
    save('duoinit_check',rows)
    print({k:max(r[k]for r in rows)for k in list(rows[0])[4:]})
if __name__=='__main__':run()
