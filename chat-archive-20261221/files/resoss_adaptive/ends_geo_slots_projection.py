"""Projection accuracy given exact moments of the local quadrature model.

This is an approximation diagnostic. Information, AUROC and test log score
against the physical simulator must be measured independently.
"""
from common import np,sys,table,save,ci,time
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
from ends_geo_dev import DESIGN
from ends_audit_local import predict,frame
from ends_layer import shortcut
from paired_stats import adjust
from scipy.stats import ttest_1samp
import ends_geo_slots_tensor as tensor
import ends_geo_slots_solver as solver

METHODS=('weighted','approx','noinit','plain','plainapprox','meanlogit',
         'skip','cheap','analytic11','analytic22')
PRIMARY=('plain_difference','mean_difference','boundary_difference','physical_difference')
N=128
REPS=16

def one(i,u,dev=False):
    m,K,c=DESIGN[i];tau=c/K
    seed=3009148000+100*i if dev else 3009150000+1000*i+10*u
    n=8 if dev else N
    d=draws(n,K,m,seed)
    g=np.random.default_rng(seed+1)
    y=simulate(d,m,AMP*g.choice([-1.,1.],size=n),tau)[0]
    args=frame(y,m,tau)
    p,q,v=tensor.project(args,m,tau,details=True)
    a=tensor.read(args,tau,p)
    pp,qq=tensor.project(args,m,tau,weight=False)
    b=tensor.read(args,tau,pp,weight=False)
    f=predict(y,m,tau)
    check=max(np.max(abs(q-np.tanh(f))),np.max(abs(q-qq)))
    assert check<1.e-7,check
    signals=dict(weighted=a[:,0],approx=a[:,1],noinit=a[:,2],plain=b[:,0],plainapprox=b[:,1],
                 meanlogit=np.tanh(v[:,0]),skip=np.tanh(shortcut(y,m,tau)),
                 cheap=np.tanh(predict(y,m,tau,thermal=1,clock=2,sensor=5)),
                 analytic11=np.tanh(solver.predict(y,m,tau)),
                 analytic22=np.tanh(solver.predict(y,m,tau,thermal=2,clock=2)))
    vals=dict(i=i,m=m,K=K,c=c,u=u,n=n,seed=seed,check=check,
              rms2=np.mean(q*q),logvar=np.mean(v[:,1]-v[:,0]**2),alpha=p[:,10].mean())
    for k in METHODS:
        s=signals[k]
        vals['mse_'+k]=np.mean((q-s)**2)
        vals['project_'+k]=np.mean((q-np.clip(s,-1.,1.))**2)
        vals['max_'+k]=np.max(abs(q-s))
        vals['outside_'+k]=np.mean(abs(s)>1.)
    vals.update(plain_difference=vals['mse_plain']-vals['mse_weighted'],
                mean_difference=vals['mse_meanlogit']-vals['mse_weighted'],
                boundary_difference=vals['mse_approx']-vals['mse_weighted'],
                physical_difference=vals['mse_analytic11']-vals['mse_approx'])
    if not np.isfinite(list(vals.values())).all():raise ArithmeticError('Nonfinite projection error.')
    return vals

def run():
    for i in (0,3,9,12):one(i,0,True)
    rows=[]
    for i in range(len(DESIGN)):
        start=time.perf_counter()
        for u in range(REPS):rows.append(one(i,u))
        save('ends_geo_slots_projection',rows)
        print(i,round(time.perf_counter()-start,1),*[float('%.4g'%np.mean([x['mse_'+k]for x in rows[-REPS:]]))
              for k in ('weighted','approx','plain','meanlogit','analytic11')],flush=True)
    report()

def report():
    rows=table('ends_geo_slots_projection')
    assert len(rows)==len(DESIGN)*REPS
    estimates=[];tests=[];seeds=set()
    for i,(m,K,c)in enumerate(DESIGN):
        d=rows[i*REPS:(i+1)*REPS]
        for j,q in enumerate(d):
            assert (int(q['i']),int(q['m']),int(q['K']),float(q['c']),int(q['u']))==(i,m,K,c,j)
            assert int(q['n'])==N and float(q['check'])<1.e-7
            seed=3009150000+1000*i+10*j
            assert int(q['seed'])==seed
            for s in (seed,seed+1):
                assert s not in seeds
                seeds.add(s)
        for key in list(d[0])[7:]:
            v=np.array([float(q[key])for q in d]);a,l,h=ci(v)
            row=dict(i=i,m=m,K=K,c=c,key=key,mean=a,se=v.std(ddof=1)/np.sqrt(len(v)),
                     lo=l,hi=h,max=np.max(v),min=np.min(v),wins=int(np.sum(v>0.)))
            estimates.append(row)
            if key in PRIMARY:
                p=ttest_1samp(v,0.).pvalue if np.ptp(v)>0. else 1.
                tests.append(dict(**row,p=p,primary=1,holm=0.))
    assert adjust(tests)==len(PRIMARY)*len(DESIGN)
    for key in PRIMARY:
        z=[q for q in tests if q['key']==key and q['holm']<.05]
        print(key,sum(q['mean']>0 for q in z),sum(q['mean']<0 for q in z))
    save('ends_geo_slots_projection_estimates',estimates)
    save('ends_geo_slots_projection_tests',tests)

if __name__=='__main__':{'run':run,'report':report}[sys.argv[1]]()
