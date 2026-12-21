"""Pilot for fixed-budget training on physically paired labels."""
from common import np,time,save
from period_core import draws
from period_bounded import simulate
from posterior_gate import AMP
import ends_feedback as feedback
import ends_geo_pf_map as transport
import ends_geo_pf_static as static
import ends_geo_pf_smooth as smooth
import ends_geo_bound_refine as readout
import ends_geo_bound_study as study
from ends_geo_bound import reward

def gen(i,n,seed,*,all_=True):
    m,K,c=study.DESIGN[i];tau=c/K
    d=draws(n,K,m,seed)
    costs={}
    t0=time.perf_counter()
    b=feedback.bundle(d,m,tau,np.random.default_rng(seed+1),cap=1.,details=True)
    y,M,r=feedback.draw(b)
    costs['feedback']=time.perf_counter()-t0
    t0=time.perf_counter()
    f,X=readout.inputs(y,m,tau)
    costs['features']=time.perf_counter()-t0
    teachers={}
    if all_:
        t0=time.perf_counter()
        sign=b['s']
        x=np.where(sign[:,None]>0.,b['xp'],b['xn'])
        raw=(np.sqrt(2.)*x.real,-np.sqrt(2.)*x.imag)+d[2:9]+(np.zeros_like(d[9]),)
        pred=simulate(raw,m,-sign*AMP,tau)[0]
        E=np.sum(abs((y-pred)/d[6][:,None,:])**2,axis=(1,2))
        E0=np.sum(d[9]**2,axis=(1,2,3))
        plain=np.tanh(.25*sign*(E-E0))
        costs['direct']=time.perf_counter()-t0
        teachers.update(hard=sign,direct=plain,causal=r)
    configs=[('smooth',smooth,dict(sweeps=2))]
    if all_:configs+=[('map',transport,{}),('static',static,dict(schedule=smooth.FULL))]
    for name,mod,opt in configs:
        t0=time.perf_counter()
        v=mod.bank(d,m,tau,seed+1,mode='feedback',chunk=128,**opt)
        assert np.array_equal(v['y'],y) and np.array_equal(v['M'],M)
        teachers[name]=v['label']
        costs[name]=time.perf_counter()-t0
    return f,X,M,teachers,costs

def run():
    rows=[]
    for i in (0,1,2,3,4,5,6,9,12):
        seed=3008560000+1000*i
        a,X,M,t,costs=gen(i,4096,seed)
        f,Z,W,u,test=gen(i,4096,seed+10,all_=False)
        r=u['smooth']
        print('design',i,*study.DESIGN[i],{k:round(v,2)for k,v in costs.items()})
        for n in (32,128,512):
            vals=[]
            for name,y in t.items():
                beta=[]
                for start in range(0,len(y),n):
                    s=slice(start,start+n)
                    beta.append(readout.fit(a[s],X[s],y[s],M[s]))
                q=np.array(beta).T
                g=readout.apply(f[:,None],Z,q)[1]
                change=W[:,None]*(reward(g,r[:,None])-reward(f,r)[:,None])
                avg=change.mean(0);testavg=change.mean(1)
                row=dict(i=i,m=study.DESIGN[i][0],K=study.DESIGN[i][1],c=study.DESIGN[i][2],
                    seed=seed,n=n,method=name,gain=change.mean(),
                    train_se=avg.std(ddof=1)/np.sqrt(len(avg)),test_se=testavg.std(ddof=1)/np.sqrt(len(f)),
                    wins=np.mean(avg>0.),teacher=np.mean(M*(y-np.tanh(a))**2))
                rows.append(row)
                vals.append(name+' %.3g'%row['gain'])
            print(n,*vals,flush=True)
        save('ends_geo_pf_readout_dev',rows)

if __name__=='__main__':run()
