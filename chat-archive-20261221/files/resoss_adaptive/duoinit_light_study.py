"""Fresh paired score and fixed-readout diagnostics, without fitting any model.

K=12, 24 independent blocks of 2048 paths, four durations and three resonances.
The compact H gate and two-gain analytic zero-residual readout are fixed.
Compare centered light, unshifted centered, fc and the exact full projection.
"""
from common import np,save,sys,time
import duoinit_core as full
import duoinit_light as light
from duoinit_fastlaw import static_law
from duoinit_gate import gate
from duo_moments import correct,poly,AMP
from duo_obs import features
from duo_shared import prepare
from duo_net import evaluation
from scipy.special import softmax
from duo_physics import labels as old
from duoinit_study import N,BATCH,K,TAU,REPS,CASES
METHODS=('full','light','full0','centered','joint','fc','light_joint','light_fc','light_noclock')
def seed(m,i,u):return 2440000000+5000000*i+1000000*(m-1)+10000*u
def have_seeds():
    chosen=[seed(*c)+k+j for c in CASES for k in (0,1000,2000)for j in range(N//BATCH)]
    assert min(chosen)>=2440000000 and max(chosen)<2460000000 and len(set(chosen))==len(chosen)

def readout(y,m,tau):
    x=prepare(features(y,m,tau),24.)
    e=evaluation(x,nodes=18,triangles=False)
    return softmax(e['lp']+e['logw'],axis=1)@e['P']

def batch(m,tau,s):
    times={}
    a=time.perf_counter()
    d=full.draws(BATCH,K,m,s,tau)
    t=np.random.default_rng(s+1000).uniform(-AMP,AMP,(BATCH,2))
    times['draw']=time.perf_counter()-a
    methods={
        'full':lambda:full.labels(d,m,t,tau,details=True),
        'light':lambda:light.labels(d,m,t,tau,details=True),
        'old':lambda:old(d,m,t,tau,blind=True)}
    measured={}
    for key in np.random.default_rng(s+2000).permutation(['light','old','full']):
        start=time.perf_counter()
        measured[key]=methods[key]()
        times[key]=time.perf_counter()-start
    y,f=measured['full']
    y0,l=measured['light']
    y1,b=measured['old']
    assert np.array_equal(y,y0) and np.array_equal(y,y1) and np.array_equal(l['fc'],b['fc'])
    start=time.perf_counter()
    law=static_law(d,m,y,tau)
    B,T=gate(law,law['H'],4)
    times['law_gate']=time.perf_counter()-start
    a=full.contract(l['initial_no_clock'],l['field'],l['div'])
    scores=dict(full=f['reduced'],light=l['reduced'],full0=f['minimum'],centered=l['centered'],
            joint=l['joint'],fc=l['fc'],light_joint=l['joint']+l['change'],
            light_fc=l['fc']+l['change'],light_noclock=l['fc']+a)
    start=time.perf_counter()
    targets={k:correct(t,scores[k],B,4)for k in METHODS}
    times['label']=(time.perf_counter()-start)/len(METHODS)
    start=time.perf_counter()
    obs=readout(y,m,tau)
    times['readout']=time.perf_counter()-start
    return dict(scores=np.stack([scores[k]for k in METHODS],axis=1),
                targets=np.stack([targets[k]for k in METHODS],axis=1),working=T,obs=obs,t=t,
                ctl=l['change'],initial=np.stack([f['initial_qp'],l['initial_qp']],axis=1)),times

def trial(m,i,u):
    tau=TAU[i]
    s=seed(m,i,u)
    blocks,clocks=zip(*(batch(m,tau,s+j)for j in range(N//BATCH)))
    x={k:np.concatenate([d[k]for d in blocks])for k in blocks[0]}
    costs={k:sum(d[k]for d in clocks)for k in clocks[0]}
    out=dict(m=m,i=i,u=u,tau=tau,n=N,seed=s,**{'time_'+k:v for k,v in costs.items()})
    for name,data in [('score',x['scores']),('target',x['targets']),
                      ('teacher_res',x['targets']-x['working'][:,None,:]),
                      ('natural',x['targets']-x['obs'][:,None,:])]:
        for j,k in enumerate(METHODS):
            stats=data[:,j]
            out[name+'_'+k]=np.mean(np.sum(stats**2,axis=1))
            if name=='natural':
                diff=stats-stats.mean(0)
                out['variance_'+k]=np.sum(diff**2)/(N-1)
                out['gap_'+k]=np.mean(np.sum((stats-data[:,0])**2,axis=1))
    # Shift relative to the centered light control, checked without using true X.
    for name,v in [('light_full',x['targets'][:,1]-x['targets'][:,0]),
                   ('light_base',x['targets'][:,1]-x['targets'][:,3]),
                   ('light_truth',x['targets'][:,1]-poly(x['t']/AMP))]:
        probe=np.column_stack([np.ones(N),x['obs'][:,:2],x['working'][:,:2]])
        r=probe.T@v/N
        for j,row in enumerate(r):
            for k,val in enumerate(row):out[f'probe_{name}_{j}_{k}']=val
    for j in range(2):out['initial_'+str(j)]=np.mean(np.sum(x['initial'][:,j]**2,axis=1))
    out['initial_gap']=np.mean(np.sum((x['initial'][:,1]-x['initial'][:,0])**2,axis=1))
    return out
def run(worker=0,total=1):
    have_seeds()
    batch(3,.72,2460010000+10000*worker)
    rows=[]
    for j,c in enumerate(CASES):
        if j%total!=worker:continue
        start=time.perf_counter()
        rows.append(trial(*c))
        if j%(6*total)<total:
            save('duoinit_light_study_'+str(worker),rows)
            print(j,c,round(time.perf_counter()-start,3),flush=True)
    save('duoinit_light_study_'+str(worker),rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
