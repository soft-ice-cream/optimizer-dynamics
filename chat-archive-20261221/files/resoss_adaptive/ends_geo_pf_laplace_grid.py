"""Additional development of observation-only quadrature resolution."""
from common import np,time,save
import ends_geo_pf_laplace as lap
import ends_geo_pf_smooth as sm
import ends_geo_quadrature as quad
import ends_geo_bound_study as study
from period_core import draws

def run():
    rows=[]
    for i in (0,1,2,3):
        m,K,c=study.DESIGN[i];tau=c/K
        seed=3008660000+1000*i;n=1024
        d=draws(n,K,m,seed)
        y,M,r=sm.labels(d,m,tau,seed+1,sweeps=2,chunk=128)
        f=study.base(y,m,tau)
        old=study.bound.reward(f,r)
        base=np.tanh(f)
        settings=(('q22',2,2,3,0),('q33',3,3,4,0),('l21',2,1,2,2),('l12',1,2,2,2),
                  ('l31',3,1,2,2),('l22',2,2,2,2))
        pred={}
        for name,heat,sensor,clock,sw in settings:
            start=time.perf_counter()
            opts=dict(thermal=heat,sensor=sensor,clock=clock,detune=9,prior_order=7)
            if sw:z=lap.predict(y,m,tau,sweeps=sw,**opts)
            else:z=quad.predict(y,m,tau,**opts)
            dt=time.perf_counter()-start
            z=np.clip(z,-10.,10.)
            pred[name]=z
            s=np.tanh(z)
            gain=study.bound.reward(z,r)-old
            u=np.arctanh(.55*base+.45*s)
            blend=study.bound.reward(u,r)-old
            rows.append(dict(m=m,K=K,c=c,name=name,seed=seed,n=n,gain=gain.mean(),
                se=gain.std()/np.sqrt(n),blend=blend.mean(),blend_se=blend.std()/np.sqrt(n),sec=dt))
            print(m,c,name,'%.5g %.5g %.5g %.5g %.2f'%(gain.mean(),gain.std()/np.sqrt(n),
                  blend.mean(),blend.std()/np.sqrt(n),dt),flush=True)
            save('ends_geo_pf_laplace_grid',rows)

if __name__=='__main__':run()
