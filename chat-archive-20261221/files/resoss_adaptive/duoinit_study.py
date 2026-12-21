"""Score-level checks, no network training or blind neural model tests.

Fixed before generating the study seeds. K=12, all m=1..3 and four
durations, 24 independent blocks of 2048 trajectories each. Command:
python duoinit_study.py 0 2 and python duoinit_study.py 1 2.
Compare only the scores and teachers, with the H gate as the common primary
readout. M is a sensitivity proxy. The known-initial-state gate is a
deliberately invalid control when used with a shifted-initial-state score.
"""
from common import np,time,sys,save
import duoinit_core as dc
from duo_precision import gate
from duo_obs import teacher
from duo_moments import correct,poly,AMP
from duo_physics import labels as physical
TAU=(.0025,.03,.12,.72)
K,N,REPS,BATCH=12,2048,24,256
CASES=[(m,i,u)for u in range(REPS)for i in range(4)for m in (1,2,3)]
def seed(m,i,u):return 2410000000+5000000*i+1000000*(m-1)+10000*u
def check():
    chosen=[seed(*c)+k+j for c in CASES for k in (0,1000)for j in range(N//BATCH)]
    assert len(set(chosen))==len(chosen) and min(chosen)>=2410000000 and max(chosen)<2430000000
def inner(x,y):return np.mean((x*y).sum(-1))
def probe(out,prefix,values,items):
    for k,f in items.items():
        a=f@values/len(f)
        for j,v in enumerate(a):out[prefix+'_'+k+'_'+str(j)]=v
def moments(out,prefix,x,y):
    out[prefix+'_base']=inner(x,x)
    out[prefix+'_moved']=inner(y,y)
    out[prefix+'_shift']=inner(y-x,y-x)
def columns(out,prefix,x,y):
    moments(out,prefix,x,y)
    moments(out,prefix+'_gain1',x[:,:1],y[:,:1])
    moments(out,prefix+'_gain2',x[:,1:2],y[:,1:2])
    for tag,sg in [('sum',1.),('difference',-1.)]:
        moments(out,prefix+'_'+tag,(x[:,:1]+sg*x[:,1:2])*.5,(y[:,:1]+sg*y[:,1:2])*.5)
def batch(m,tau,s):
    d=dc.draws(BATCH,K,m,s,tau)
    t=np.random.default_rng(s+1000).uniform(-AMP,AMP,(BATCH,2))
    y,e=dc.labels(d,m,t,tau,details=True)
    z,f=physical(d,m,t,tau,blind=True)
    assert abs(z-y).max()<1.e-9
    law=dc.static_law(d,m,y,tau)
    baseline=teacher(d,m,y,tau)
    a=e['minimum']
    b=e['reduced']
    B,b0=gate(law,law['H'],4)
    Bm,_=gate(law,law['M'],4)
    Bx,_=gate(baseline,baseline['M'],4)
    apply=lambda scores,T:correct(t,scores,T,4)
    va,vb=apply(a,B),apply(b,B)
    xa,xb=apply(a,Bx),apply(b,Bx)
    ma,mb=apply(a,Bm),apply(b,Bm)
    exact=poly(t/AMP)
    out={}
    columns(out,'score',a,b)
    columns(out,'posterior_H',va,vb)
    moments(out,'posterior_M',ma,mb)
    moments(out,'gradient_H',va-b0,vb-b0)
    moments(out,'gradient_M',ma-b0,mb-b0)
    moments(out,'fixed_vs_fc',f['fc'],a)
    moments(out,'moved_vs_fc',f['fc'],b)
    moments(out,'raw_vs_moved',e['path'],b)
    out['raw_energy']=e['energy'].sum(1).mean()
    out['raw_m2']=inner(e['path'],e['path'])
    out['heat_m2']=inner(f['heat'],f['heat'])
    out['M_trace']=np.trace(law['M'],axis1=1,axis2=2).mean()
    out['H_trace']=np.trace(law['H'],axis1=1,axis2=2).mean()
    out['Mraw_below_H']=np.mean(np.linalg.eigvalsh(law['Mraw']-law['H'])[:,0]<-1.e-10)
    out['hot_rate']=np.mean(e['peak']>4.)
    out['clock_fraction']=np.mean(dc.mask(d))
    common=dict(one=np.ones(len(t)),obs1=np.tanh(law['s'][:,0]),obs2=np.tanh(law['s'][:,1]))
    q=common.copy()
    q.update(theta1=t[:,0],theta2=t[:,1],duration_scaled=np.tanh(law['s'].sum(1)/tau),
             independent=1.-dc.mask(d),sensor=d[6][:,1]-.09)
    probe(out,'weak_score',b-a,q)
    probe(out,'weak_H',vb-va,common)
    probe(out,'weak_M',mb-ma,common)
    probe(out,'weak_truth',vb-exact,common)
    probe(out,'bad_real',xb-xa,common)
    # B(X) in [0,1]. E[delta T]=A/6 E[d*tanh(d/tau)] by Gaussian IBP and zero flux.
    div=e['div']
    signed=np.tanh(div/tau)
    actual=.5*AMP*(1.-(t/AMP)**2)*(.5-.5*signed)*(b-a)
    prediction=(AMP/6.)*div*signed
    for l in range(2):
        out['bad_direct_'+str(l)]=actual[:,l].mean()
        out['bad_exact_'+str(l)]=prediction[:,l].mean()
        out['bad_gap_'+str(l)]=(actual[:,l]-prediction[:,l]).mean()
    return out
def trial(m,i,u):
    s=seed(m,i,u)
    tau=TAU[i]
    v=[batch(m,tau,s+j)for j in range(N//BATCH)]
    return dict(m=m,i=i,tau=tau,u=u,n=N,seed=s,**{k:np.mean([x[k]for x in v])for k in v[0]})
def run(worker=0,total=1):
    check()
    assert 0<=worker<total
    rows=[]
    for j,c in enumerate(CASES):
        if j%total!=worker:continue
        start=time.perf_counter()
        rows.append(trial(*c))
        if j%(6*total)<total:
            save('duoinit_study_'+str(worker),rows)
            print(j,c,round(time.perf_counter()-start,3),flush=True)
    save('duoinit_study_'+str(worker),rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
