"""Independent pilot of the gate. Folds share training records."""
from common import np,time,save
from period_core import draws
import ends_geo_pf_gate as gate
import ends_geo_pf_smooth as sm
import ends_geo_bound_study as study
from ends_geo_bound import reward

def check():
    rng=np.random.default_rng(3008699000)
    X=rng.normal(size=(40,9));f=rng.normal(size=(40,3))
    r=np.tanh(rng.normal(size=40))
    rows=[]
    for temp in (False,True):
        v=rng.normal(size=27+3*int(temp))*.1
        fun=lambda t:gate.objective(t,f,X,r,temp,.00012,.003)
        val,grad=fun(v)
        h=np.eye(len(v))*1.e-5
        ref=np.array([(fun(v+u)[0]-fun(v-u)[0])/2.e-5 for u in h])
        err=np.max(abs(grad-ref))
        logit=gate.predict(v,f,X,temp)
        target=np.mean(np.log(2.)-reward(logit,r))+.5*(.00012*np.sum(v[:27]**2)+.003*np.sum(v[27:]**2))
        gap=abs(val-target)
        assert max(err,gap)<1.e-8
        rows.append(dict(temp=temp,error=err,loss=gap))
    save('ends_geo_pf_gate_check',rows)

def run():
    rows=[]
    for i in (0,1,2,3):
        m,K,c=study.DESIGN[i];tau=c/K
        seed=3008700000+i*1000;n=4096
        d=draws(n,K,m,seed)
        tic=time.perf_counter()
        y,M,r=sm.labels(d,m,tau,seed+1,sweeps=2,chunk=128)
        f,X=gate.inputs(y,m,tau)
        print('design',i,'elapsed',round(time.perf_counter()-tic,1))
        p=dict(q22=f[:,1],lap=f[:,2],blend=gate.blend(f),blend2=gate.blend(f,base=1))
        for name,temp,size,reg in (('temperature',True,1,.00012),('gate',False,9,.00012),
                          ('joint',True,9,.00012),('ridge',True,9,.001),('static',False,1,.00012)):
            u=np.empty(n)
            for j in range(4):
                test=np.arange(n)%4==j
                beta=gate.fit(f[~test],X[~test,:size],r[~test],temp=temp,reg=reg)
                u[test]=gate.predict(beta,f[test],X[test,:size],temp=temp)
            p[name]=u
        for name,v in p.items():
            change=reward(v,r)-reward(f[:,0],r)
            vs=reward(v,r)-reward(p['blend2'],r)
            row=dict(m=m,K=K,c=c,seed=seed,n=n,name=name,gain=change.mean(),
                     se=change.std()/np.sqrt(n),vs=vs.mean(),vs_se=vs.std()/np.sqrt(n))
            rows.append(row)
            print(name,'%.4g %.3g %.4g %.3g'%(row['gain'],row['se'],row['vs'],row['vs_se']),flush=True)
        save('ends_geo_pf_gate_dev',rows)
if __name__=='__main__':
    check()
    run()
