"""Read-only replay of existing supervised data. No network optimization or new draw selection."""
from common import *
import posterior_plan as plan
import period_bounded as bounded
import period_tangent_resonant as corrected
from period_shift import direction, smooth
from posterior_gate import coupling
def check(m,u):
    base=plan.seed(m,u)
    old=plan.load(plan.src(m,u))
    tr=old['train']
    assert len(tr['force_clock'])==plan.N and 'force_clock' not in old['test']
    rows=[]
    for j in range(0,plan.N,256):
        sl=slice(j,j+256)
        origin=base+j//256
        data=plan.draws(256,plan.K,m,origin)
        z=np.random.default_rng(origin+1000).normal(size=256)
        t,jac=coupling(z)
        y,labels,peak=corrected.labels(data,m,t)
        assert np.array_equal(z,tr['z'][sl])
        assert np.array_equal(peak,tr['peak'][sl])
        assert np.array_equal(tr['force'][sl],labels['force']*jac)
        assert np.array_equal(tr['path'][sl],labels['path']*jac)
        x=smooth(data,y)
        u1=direction(x,data,m)
        u2=corrected.direction(data,m,y)
        diff=np.max(abs(u1-u2),axis=(1,2,3))
        changed=abs(tr['force_clock'][sl]-labels['force_clock']*jac)
        delta=np.sqrt(2.)*np.max(abs(x),axis=(1,2))
        new=labels['force_clock']*jac
        if (diff>1.e-12).any():
            # Verify original label against the exact cache where the distinction matters.
            yo,lo,_=bounded.labels(data,m,t)
            assert np.array_equal(y,yo)
            assert np.array_equal(tr['force_clock'][sl],lo['force_clock']*jac)
        rows.append(dict(n=len(y),saturated=int((peak>4).sum()),carrier=int((delta>4).sum()),
                         direction=int((diff>1.e-12).sum()),label=int((changed>1.e-10).sum()),
                         label32=int((new.astype(np.float32)!=tr['force_clock'][sl].astype(np.float32)).sum()),
                         max_velocity=float(diff.max()),max_label=float(changed.max()),
                         l2=float(np.sum(changed**2))))
    return dict(m=m,u=u,seed=base,**{k:(max if k.startswith('max') else sum)(z[k] for z in rows) for k in rows[0]})
def main():
    assert plan.identity()==read('posterior_bound_sources')
    table=[]
    seeds=set()
    for m,u in plan.CASES:
        s=plan.seed(m,u)
        used=[s+i+p+r for i in range(plan.LARGE//256) for p in (0,1000) for r in (0,20000)]
        assert len(set(used))==len(used) and not seeds.intersection(used)
        seeds.update(used)
        table.append(check(m,u))
        if u%6==0 and m==3:print('through repetition',u,flush=True)
    save('counterexample_scope',table)
    for m in [1,2,3]:
        print(m,{k:(max if k.startswith('max') else sum)(z[k] for z in table if z['m']==m)
                 for k in table[0] if k not in ['m','u','seed']},flush=True)
    print('unique physical and parameter seeds',len(seeds))
if __name__=='__main__':main()
