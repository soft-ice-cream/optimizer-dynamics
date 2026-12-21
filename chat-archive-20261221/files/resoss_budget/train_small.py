"""Exploratory wall-time and 40-step training checks. See train_plan.md before use."""
from repeat import *
ARMS=['raw','step','orbit','avg','d3','only']
NSEED=8
SF=.33
BUDGET=3.
def initialize(i):
    rng=np.random.default_rng(10290301+103*i)
    for k,v in W.items():
        b=(35 if k.startswith('head.body.0') else 32)**-.5
        v[:]=rng.uniform(-b,b,v.shape)
def snapshot():
    return {k:x.copy() for k,x in W.items()}
def update(plan,seed,name,t,state):
    if name=='only':
        n=round(SF*float(plan['avg']['budget'])/float(plan['avg']['cl']))
        j=part(n,seed+50,False,None,'avg',0.)
    else:
        j=execute(plan[name],seed,False,SF)
    g=pack(j/max(1.,np.linalg.norm(j)))
    lr=.004*(.04+.48*(1+np.cos(np.pi*min(t,40)/40)))
    first,second=state
    for key,v in W.items():
        first[key]=.9*first[key]+.1*g[key]
        second[key]=.999*second[key]+.001*g[key]**2
        v*=1-.01*lr
        v-=lr*first[key]/(1-.9**(t+1))/(np.sqrt(second[key]/(1-.999**(t+1)))+1.e-8)
    assert all(np.isfinite(v).all() for v in W.values())
def run():
    plan=getplan(0)
    table=[];timings=[]
    rng=np.random.default_rng(11107)
    for name in ARMS:
        execute(plan['avg' if name=='only' else name],11080000,False,SF)
    for i in range(NSEED):
        for name in rng.permutation(ARMS):
            initialize(i);states=[{k:np.zeros_like(v) for k,v in W.items()} for j in range(2)]
            total=0.;step=0;wall=None;at40=None
            while step<40 or total<=BUDGET:
                before=snapshot()
                seed=11100000+10000*i+100*step
                start=time.perf_counter()
                update(plan,seed,name,step,states)
                dt=time.perf_counter()-start
                if total<=BUDGET<total+dt:wall=(before,total,step)
                total+=dt;step+=1
                timings.append(dict(rep=i,method=name,step=step,seconds=dt,elapsed=total))
                if step==40:at40=(snapshot(),total,step)
                if step>=99:raise RuntimeError('seed interval exhausted')
            for tag,(params,seconds,steps) in [('wall',wall),('fix',at40)]:
                assert steps>0
                table.append(dict(rep=i,method=name,tag=tag,seconds=seconds,steps=steps))
                np.savez_compressed(OUT/f'learner_{tag}_{i}_{name}.npz',**params)
            print(i,name,wall[-1],round(wall[1],3),flush=True)
        save('train_cost',timings);save('train_index',table)
    evaluate()
def evaluate():
    tests=[sample(4096,seed,bool(i),'raw') for i,seed in enumerate([11920100,11920200])]
    table=load('train_index')
    for r in table:
        with np.load(OUT/("learner_%s_%s_%s.npz"%(r['tag'],r['rep'],r['method']))) as f:
            W.update(dict(f))
        for j,(x,y) in enumerate(tests):
            err=[]
            for sl in np.array_split(np.arange(len(x)),8):
                d,g,rot,_=model(x[sl])
                a,b,c=(y[sl]*rot).transpose(2,0,1)
                err.append(abs(d+g*a-b)**2)
            r['mse'+str(j)]=float(np.mean(err))
    save('train_mse',table)
    stats=[]
    for tag in ('wall','fix'):
        def arr(m,k):
            return np.array([float(r[k]) for r in table if r['method']==m and r['tag']==tag])
        for test in (0,1):
            key='mse'+str(test);x=arr('avg',key)
            for m in ARMS:
                y=arr(m,key);a,b,c=ci(y-x)
                stats.append(dict(tag=tag,test=test,method=m,mean=y.mean(),sd=y.std(ddof=1),diff_to_avg=a,
                   lo=b,hi=c,avg_wins=(y>x).sum(),steps=arr(m,'steps').mean(),t=arr(m,'seconds').mean()))
    save('training',stats)
if __name__=='__main__':run()
