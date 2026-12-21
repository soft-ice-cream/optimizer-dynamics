"""Post hoc audit of the optional sensitivity cap on the sensor study.

Replays the stored simulator seeds. No new test of primary hypotheses.
"""
from common import np,table,save
from period_core import draws
from mixture_limit_precision import bounded_control
from mixture_limit import predict
from origin_project import labels

def replay(workers=2):
    rows=sum([table(f'mixture_limit_sensor_run_{j}')for j in range(workers)],[])
    assert len(rows)==27*24 and len({r['seed'] for r in rows})==27*24
    out=[]
    for i in range(9):
        for m in (1,2,3):
            sub=[r for r in rows if int(r['i'])==i and int(r['m'])==m]
            assert len(sub)==24
            vals=[];errors=[];diff=[]
            for r in sub:
                n,K,seed=[int(r[k]) for k in ('n','K','seed')]
                tau=float(r['tau']);c=float(r['c'])
                d=draws(n,K,m,seed)
                t=np.random.default_rng(seed+10).uniform(-.8,.8,n)
                y,L=labels(d,m,t,tau)
                g=predict(y,m,tau)
                s=bounded_control(d,y,m,t,tau,details=True)
                gain=lambda v:-np.mean(v*(2.*(L['origin']-g)+v))
                errors.append(abs(gain(s['raw'])-float(r['sensor_minus_base'])))
                vals.append(s['ratio'])
                diff.append(gain(s['delta'])-gain(s['raw']))
            ratio=np.concatenate(vals)
            assert max(errors)<1.e-10 and np.isfinite(ratio).all()
            out.append(dict(i=i,m=m,K=K,c=c,n=len(ratio),num=(ratio>1.).sum(),
               q99=np.quantile(ratio,.99),maximum=ratio.max(),
               diff=np.mean(diff),replay_error=max(errors)))
            print(i,m,out[-1]['num'],round(ratio.max(),5),flush=True)
        save('mixture_limit_cap_check',out)
    return out

def stress():
    # Artificial wrap-heavy sequence. It exists to exercise the clipping
    # path and does not count as an independent sample from the simulator.
    K=256;n=5;m=1;tau=.0001/K
    d=draws(n,K,m,1978910000)
    t=np.zeros(n)
    y=np.ones((n,K,2),complex)
    y[:,:,0]=np.exp(2j*np.pi*np.arange(K)/3.)
    y[:,:,1]=y[:,:,0]
    a=bounded_control(d,y,m,t,tau,details=True)
    dn=tuple(v.copy()for v in d)
    dn[6][:]=[.137,.057]
    dn[9][:]*=(d[6]/dn[6])[:,None,:,None]
    b=bounded_control(dn,y,m,t,tau,details=True)
    assert np.max(abs(a['ratio']-b['ratio']))<1.e-9
    assert np.min(a['factor'])<1.
    print('stress',a['ratio'],flush=True)

if __name__=='__main__':
    stress()
    print('replayed',sum(r['n'] for r in replay()))
